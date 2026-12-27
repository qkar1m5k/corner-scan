"""Computer vision pipeline: ArUco detection, 3D pose & self-calibration, and ortho-rectification."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps
from scipy.optimize import least_squares

from .rig_spec import (
    PLANE_TO_VIEW,
    VIEW_TO_PLANE,
    MarkerSpec,
    PlaneName,
    RigSpec,
    ViewName,
    build_rig_spec,
    infer_rig_size_from_ids,
    plane_uv_to_3d,
)


@dataclass
class DetectedMarker:
    marker_id: int
    spec: MarkerSpec
    corners_img: np.ndarray  # (4, 2) float64 in image pixels


@dataclass
class CameraCalibration:
    """Solved camera intrinsics, extrinsics, and planar fallback homography for one photo."""

    image_path: str
    image_width: int
    image_height: int
    rig_spec: RigSpec
    primary_plane: PlaneName
    primary_view: ViewName
    detected_markers: List[DetectedMarker]
    planes_detected: List[PlaneName]
    K: np.ndarray                # (3, 3)
    dist_coeffs: np.ndarray      # (5,)
    rvec: np.ndarray             # (3, 1)
    tvec: np.ndarray             # (3, 1)
    homography_uv_to_img: Optional[np.ndarray]  # (3, 3) for primary_plane at offset=0
    rmse_px: float
    rmse_mm: float
    self_calibrated: bool
    exif: Dict[str, Any] = field(default_factory=dict)

    @property
    def camera_position_3d(self) -> np.ndarray:
        """Camera optical center in 3D rig coordinates (X, Y, Z) in mm."""
        R, _ = cv2.Rodrigues(self.rvec)
        pos = -R.T @ self.tvec.reshape(3)
        return pos

    def to_dict(self) -> Dict[str, Any]:
        """Serialize calibration parameters for CAD overlay verification & offline slicing."""
        return {
            "image_path": self.image_path,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "rig_size_mm": self.rig_spec.size_mm,
            "primary_plane": self.primary_plane,
            "primary_view": self.primary_view,
            "K": self.K.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "rvec": self.rvec.reshape(3).tolist(),
            "tvec": self.tvec.reshape(3).tolist(),
            "rmse_px": self.rmse_px,
            "rmse_mm": self.rmse_mm,
            "self_calibrated": self.self_calibrated,
        }


def load_image_and_exif(path: str | Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load BGR uint8 image (respecting EXIF orientation) and extract relevant EXIF tags."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    pil_img = Image.open(path)
    exif_dict: Dict[str, Any] = {}
    raw_exif = pil_img.getexif()
    if raw_exif:
        for tag_id, val in raw_exif.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag in ("Make", "Model", "FocalLength", "FocalLengthIn35mmFilm", "Orientation"):
                try:
                    exif_dict[tag] = float(val) if hasattr(val, "numerator") else str(val) if isinstance(val, bytes) else val
                except Exception:
                    pass

    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb = np.asarray(pil_img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, exif_dict


def _initial_intrinsics(width: int, height: int, exif: Dict[str, Any]) -> np.ndarray:
    """Estimate initial camera matrix K from EXIF 35mm equivalent focal length or sensible default."""
    max_dim = float(max(width, height))
    f35 = exif.get("FocalLengthIn35mmFilm")
    if isinstance(f35, (int, float)) and 10.0 <= float(f35) <= 200.0:
        f_px = max_dim * (float(f35) / 36.0)
    else:
        f_px = 1.1 * max_dim
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def detect_rig_markers(
    bgr: np.ndarray,
    rig_size_mm: Optional[float] = None,
) -> Tuple[RigSpec, List[DetectedMarker]]:
    """Detect DICT_4X4_250 markers on the rig using standard + CLAHE contrast passes."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 40
    params.cornerRefinementMinAccuracy = 0.02
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 45
    params.adaptiveThreshWinSizeStep = 8
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    found_by_id: Dict[int, np.ndarray] = {}

    def _run_pass(img_gray: np.ndarray) -> None:
        corners_list, ids, _ = detector.detectMarkers(img_gray)
        if ids is None:
            return
        for c, mid_arr in zip(corners_list, np.asarray(ids).ravel()):
            mid = int(mid_arr)
            if mid not in found_by_id:
                found_by_id[mid] = c.reshape(4, 2).astype(np.float64)

    _run_pass(gray)

    # Second pass with CLAHE + gentle sharpening if too few markers (e.g. laser-engraved plywood)
    if len(found_by_id) < 4:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        _run_pass(enhanced)

    if not found_by_id:
        raise ValueError(
            "No ArUco DICT_4X4_250 markers detected in image. "
            "Ensure markers are uncropped, well-lit, and belong to CornerScan rig."
        )

    inferred_size = float(rig_size_mm) if rig_size_mm is not None else infer_rig_size_from_ids(list(found_by_id.keys()))
    spec = build_rig_spec(inferred_size)

    detected: List[DetectedMarker] = []
    for mid, corners in sorted(found_by_id.items()):
        m_spec = spec.marker_by_id(mid)
        if m_spec is not None:
            detected.append(DetectedMarker(marker_id=mid, spec=m_spec, corners_img=corners))

    if not detected:
        raise ValueError(
            f"Detected marker IDs {sorted(found_by_id.keys())} do not match rig size {inferred_size} mm."
        )

    return spec, detected


def _pick_primary_plane(
    detected: List[DetectedMarker],
    expected_view: Optional[ViewName] = None,
) -> PlaneName:
    """Pick primary plane from expected view or largest pixel-area marker plane."""
    if expected_view is not None:
        return VIEW_TO_PLANE[expected_view]

    area_by_plane: Dict[PlaneName, float] = {"XY": 0.0, "XZ": 0.0, "YZ": 0.0}
    for dm in detected:
        pts = dm.corners_img.astype(np.float32)
        area = float(cv2.contourArea(pts))
        area_by_plane[dm.spec.plane] += area
    return max(area_by_plane.items(), key=lambda kv: kv[1])[0]


def solve_camera_pose(
    image_path: str | Path,
    bgr: np.ndarray,
    expected_view: Optional[ViewName] = None,
    rig_size_mm: Optional[float] = None,
    allow_self_calibration: bool = True,
) -> CameraCalibration:
    """Solve 3D camera pose (and refine focal/distortion when >=2 planes are visible)."""
    h, w = bgr.shape[:2]
    _, exif = load_image_and_exif(image_path)
    spec, detected = detect_rig_markers(bgr, rig_size_mm=rig_size_mm)

    planes_detected = sorted({dm.spec.plane for dm in detected})
    primary_plane = _pick_primary_plane(detected, expected_view=expected_view)
    primary_view = PLANE_TO_VIEW[primary_plane]

    obj_pts = np.concatenate([dm.spec.corners_3d for dm in detected], axis=0)
    img_pts = np.concatenate([dm.corners_img for dm in detected], axis=0)

    K = _initial_intrinsics(w, h, exif)
    dist = np.zeros(5, dtype=np.float64)

    non_coplanar = len(planes_detected) >= 2 and sum(1 for dm in detected if dm.spec.plane != primary_plane) >= 1

    if non_coplanar and len(obj_pts) >= 8:
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            K,
            dist,
            reprojectionError=4.0,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        else:
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, K, dist, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
    else:
        # Coplanar fallback (single plane visible): compute PnP from primary plane markers
        primary_dms = [dm for dm in detected if dm.spec.plane == primary_plane]
        if not primary_dms:
            primary_dms = detected
        p_obj = np.concatenate([dm.spec.corners_3d for dm in primary_dms], axis=0)
        p_img = np.concatenate([dm.corners_img for dm in primary_dms], axis=0)
        ok, rvec, tvec = cv2.solvePnP(p_obj, p_img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)

    if not ok:
        raise RuntimeError(f"Failed to solve PnP camera pose for {image_path}")

    self_calibrated = False
    if allow_self_calibration and non_coplanar and len(obj_pts) >= 16:
        # Refine focal length f, radial k1, rvec, tvec jointly for crisp 3D metric accuracy
        f0 = float(K[0, 0])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        x0 = np.concatenate([rvec.ravel(), tvec.ravel(), [f0, 0.0]])
        max_dim = float(max(w, h))
        lb = np.array([-np.inf] * 6 + [0.5 * max_dim, -0.4])
        ub = np.array([np.inf] * 6 + [3.0 * max_dim, 0.4])

        def _residuals(params: np.ndarray) -> np.ndarray:
            rv = params[:3].reshape(3, 1)
            tv = params[3:6].reshape(3, 1)
            f_val = params[6]
            k1_val = params[7]
            K_cur = np.array([[f_val, 0.0, cx], [0.0, f_val, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            d_cur = np.array([k1_val, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            proj, _ = cv2.projectPoints(obj_pts, rv, tv, K_cur, d_cur)
            return (proj.reshape(-1, 2) - img_pts).ravel()

        res = least_squares(_residuals, x0, bounds=(lb, ub), loss="huber", f_scale=2.0, max_nfev=80)
        if res.success or res.cost < np.sum(_residuals(x0) ** 2):
            rvec = res.x[:3].reshape(3, 1)
            tvec = res.x[3:6].reshape(3, 1)
            K = np.array([[res.x[6], 0.0, cx], [0.0, res.x[6], cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            dist = np.array([res.x[7], 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self_calibrated = True

    # Planar homography for primary plane (at offset = 0)
    prim_dms = [dm for dm in detected if dm.spec.plane == primary_plane]
    H_uv_to_img: Optional[np.ndarray] = None
    if len(prim_dms) >= 1:
        uv_pts = np.concatenate([dm.spec.corners_2d for dm in prim_dms], axis=0)
        im_pts = np.concatenate([dm.corners_img for dm in prim_dms], axis=0)
        H_uv_to_img, _ = cv2.findHomography(uv_pts, im_pts, cv2.RANSAC, 2.5)

    # Reprojection RMSE in pixels and estimated mm
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    err_px = np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)
    rmse_px = float(np.sqrt(np.mean(err_px ** 2)))

    # Metric RMSE on primary plane using homography/ray-plane intersection
    rmse_mm = _compute_plane_rmse_mm(prim_dms, K, dist, rvec, tvec, primary_plane, H_uv_to_img)

    return CameraCalibration(
        image_path=str(image_path),
        image_width=w,
        image_height=h,
        rig_spec=spec,
        primary_plane=primary_plane,
        primary_view=primary_view,
        detected_markers=detected,
        planes_detected=planes_detected,
        K=K,
        dist_coeffs=dist,
        rvec=rvec,
        tvec=tvec,
        homography_uv_to_img=H_uv_to_img,
        rmse_px=rmse_px,
        rmse_mm=rmse_mm,
        self_calibrated=self_calibrated,
        exif=exif,
    )


def bundle_adjust_calibrations(calibs: Dict[str, CameraCalibration]) -> Dict[str, CameraCalibration]:
    """Jointly refine shared camera intrinsics (f, k1) and per-view extrinsics across matching-resolution views."""
    by_res: Dict[Tuple[int, int], List[str]] = {}
    for label, cal in calibs.items():
        by_res.setdefault((cal.image_width, cal.image_height), []).append(label)

    for (w, h), labels in by_res.items():
        if len(labels) < 2:
            continue
        valid_labels = [lb for lb in labels if len(calibs[lb].detected_markers) >= 3]
        if len(valid_labels) < 2:
            continue

        cx, cy = w / 2.0, h / 2.0
        f_init = float(np.median([calibs[lb].K[0, 0] for lb in valid_labels]))
        k1_init = float(np.median([calibs[lb].dist_coeffs[0] for lb in valid_labels]))
        max_dim = float(max(w, h))

        view_data = []
        pose_init = []
        for lb in valid_labels:
            cal = calibs[lb]
            obj_pts = np.concatenate([dm.spec.corners_3d for dm in cal.detected_markers], axis=0)
            img_pts = np.concatenate([dm.corners_img for dm in cal.detected_markers], axis=0)
            view_data.append((lb, obj_pts, img_pts))
            pose_init.extend(cal.rvec.ravel().tolist())
            pose_init.extend(cal.tvec.ravel().tolist())

        x0 = np.array([f_init, k1_init] + pose_init, dtype=np.float64)
        lb_arr = np.array([0.5 * max_dim, -0.4] + [-np.inf] * len(pose_init), dtype=np.float64)
        ub_arr = np.array([3.0 * max_dim, 0.4] + [np.inf] * len(pose_init), dtype=np.float64)

        def _joint_residuals(params: np.ndarray) -> np.ndarray:
            f_val, k1_val = params[0], params[1]
            K_cur = np.array([[f_val, 0.0, cx], [0.0, f_val, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            d_cur = np.array([k1_val, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            res_parts = []
            for idx, (_, obj_pts, img_pts) in enumerate(view_data):
                off = 2 + idx * 6
                rv = params[off : off + 3].reshape(3, 1)
                tv = params[off + 3 : off + 6].reshape(3, 1)
                proj, _ = cv2.projectPoints(obj_pts, rv, tv, K_cur, d_cur)
                res_parts.append((proj.reshape(-1, 2) - img_pts).ravel())
            return np.concatenate(res_parts)

        res = least_squares(_joint_residuals, x0, bounds=(lb_arr, ub_arr), loss="huber", f_scale=2.0, max_nfev=60)
        if res.success or res.cost < np.sum(_joint_residuals(x0) ** 2):
            f_opt, k1_opt = float(res.x[0]), float(res.x[1])
            K_opt = np.array([[f_opt, 0.0, cx], [0.0, f_opt, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            d_opt = np.array([k1_opt, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            for idx, (lb, obj_pts, img_pts) in enumerate(view_data):
                off = 2 + idx * 6
                rv = res.x[off : off + 3].reshape(3, 1)
                tv = res.x[off + 3 : off + 6].reshape(3, 1)
                cal = calibs[lb]
                cal.K = K_opt.copy()
                cal.dist_coeffs = d_opt.copy()
                cal.rvec = rv
                cal.tvec = tv
                cal.self_calibrated = True
                proj, _ = cv2.projectPoints(obj_pts, rv, tv, K_opt, d_opt)
                cal.rmse_px = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))
                prim_dms = [dm for dm in cal.detected_markers if dm.spec.plane == cal.primary_plane]
                cal.rmse_mm = _compute_plane_rmse_mm(
                    prim_dms, K_opt, d_opt, rv, tv, cal.primary_plane, cal.homography_uv_to_img
                )
    return calibs


def _compute_plane_rmse_mm(
    prim_dms: List[DetectedMarker],
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    plane: PlaneName,
    H_uv_to_img: Optional[np.ndarray],
) -> float:
    if not prim_dms:
        return 0.0
    uv_true = np.concatenate([dm.spec.corners_2d for dm in prim_dms], axis=0)
    im_pts = np.concatenate([dm.corners_img for dm in prim_dms], axis=0)

    if H_uv_to_img is not None:
        H_inv = np.linalg.inv(H_uv_to_img)
        uv_est = cv2.perspectiveTransform(im_pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        err_mm = np.linalg.norm(uv_est - uv_true, axis=1)
        return float(np.sqrt(np.mean(err_mm ** 2)))

    # Ray-plane intersection fallback
    pts3d_est = image_points_to_plane_3d(im_pts, K, dist, rvec, tvec, plane, offset_mm=0.0)
    pts3d_true = plane_uv_to_3d(plane, uv_true, offset_mm=0.0)
    err_mm = np.linalg.norm(pts3d_est - pts3d_true, axis=1)
    return float(np.sqrt(np.mean(err_mm ** 2)))


def image_points_to_plane_3d(
    img_pts: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    plane: PlaneName,
    offset_mm: float = 0.0,
) -> np.ndarray:
    """Intersect camera rays through 2D image pixels with the rig plane at offset_mm."""
    img_pts = np.asarray(img_pts, dtype=np.float64).reshape(-1, 1, 2)
    undist_norm = cv2.undistortPoints(img_pts, K, dist).reshape(-1, 2)
    rays_cam = np.concatenate([undist_norm, np.ones((len(undist_norm), 1), dtype=np.float64)], axis=1)

    R, _ = cv2.Rodrigues(rvec)
    cam_pos = (-R.T @ tvec.reshape(3)).reshape(1, 3)
    rays_world = (R.T @ rays_cam.T).T  # (N, 3)

    # Plane equation: coord[axis] = offset_mm
    axis = {"XY": 2, "XZ": 1, "YZ": 0}[plane]
    denom = rays_world[:, axis]
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
    s = (offset_mm - cam_pos[0, axis]) / denom
    return cam_pos + rays_world * s[:, None]


def rectify_plane(
    bgr: np.ndarray,
    calib: CameraCalibration,
    plane: Optional[PlaneName] = None,
    offset_mm: float = 0.0,
    px_per_mm: float = 10.0,
    margin_mm: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Ortho-rectify the camera photo onto `plane` at `offset_mm` with exact `px_per_mm` scale.

    In the output rectified image:
    - Pixel (px, py) maps to plane (u_mm, v_mm):
        u_mm = px / px_per_mm - margin_mm
        v_mm = S + margin_mm - py / px_per_mm
      So (0, 0) is near the bottom-left and every pixel equals exactly (1.0 / px_per_mm) mm.
    """
    target_plane = plane or calib.primary_plane
    S = calib.rig_spec.size_mm
    span_mm = S + 2.0 * margin_mm
    out_w = int(round(span_mm * px_per_mm))
    out_h = int(round(span_mm * px_per_mm))

    px_grid = np.arange(out_w, dtype=np.float64)
    py_grid = np.arange(out_h, dtype=np.float64)
    u_vec = px_grid / px_per_mm - margin_mm
    v_vec = (S + margin_mm) - py_grid / px_per_mm
    uu, vv = np.meshgrid(u_vec, v_vec)  # (out_h, out_w)

    # Prefer 3D projection when offset_mm != 0 OR when self-calibrated / non-coplanar
    use_3d = abs(offset_mm) > 1e-6 or calib.self_calibrated or calib.homography_uv_to_img is None or target_plane != calib.primary_plane
    if use_3d:
        uv_flat = np.stack([uu.ravel(), vv.ravel()], axis=1)
        pts3d = plane_uv_to_3d(target_plane, uv_flat, offset_mm=offset_mm)
        proj, _ = cv2.projectPoints(pts3d, calib.rvec, calib.tvec, calib.K, calib.dist_coeffs)
        proj = proj.reshape(out_h, out_w, 2).astype(np.float32)
        map_x = proj[..., 0]
        map_y = proj[..., 1]
    else:
        uv_flat = np.stack([uu.ravel(), vv.ravel()], axis=1).reshape(-1, 1, 2)
        src = cv2.perspectiveTransform(uv_flat, calib.homography_uv_to_img).reshape(out_h, out_w, 2).astype(np.float32)
        map_x = src[..., 0]
        map_y = src[..., 1]

    rectified = cv2.remap(
        bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(235, 235, 235),
    )

    meta = {
        "plane": target_plane,
        "view": PLANE_TO_VIEW[target_plane],
        "offset_mm": float(offset_mm),
        "px_per_mm": float(px_per_mm),
        "mm_per_px": float(1.0 / px_per_mm),
        "rig_size_mm": float(S),
        "margin_mm": float(margin_mm),
        "width_px": out_w,
        "height_px": out_h,
    }
    return rectified, meta
