"""Object segmentation, contour/hole extraction, annotated ortho sheets, DXF/SVG, and 3D Visual Hull STL."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import ezdxf
import numpy as np
import svgwrite

from .cv_pipeline import CameraCalibration, image_points_to_plane_3d
from .rig_spec import PlaneName, RigSpec, plane_uv_to_3d, points_3d_to_plane_uv


@dataclass
class DetectedCircle:
    u_mm: float
    v_mm: float
    diameter_mm: float
    circularity: float


@dataclass
class ViewFeatures:
    plane: PlaneName
    view: str
    offset_mm: float
    px_per_mm: float
    rig_size_mm: float
    bbox_mm: Dict[str, float]            # u_min, v_min, u_max, v_max, width_mm, height_mm
    outer_contours_mm: List[List[Tuple[float, float]]]
    simplified_contours_mm: List[List[Tuple[float, float]]]
    holes_mm: List[DetectedCircle]
    mask: np.ndarray                     # (H, W) uint8 0/255 foreground mask in ortho coords
    primitives: Dict[str, Any] = None    # fitted CAD primitives (symmetry, corner radius, slopes, steps)


def build_marker_exclusion_mask(
    spec: RigSpec,
    plane: PlaneName,
    height_px: int,
    width_px: int,
    px_per_mm: float,
    margin_mm: float = 0.0,
    pad_mm: float = 2.5,
    calib: Optional[CameraCalibration] = None,
    offset_mm: float = 0.0,
) -> np.ndarray:
    """Return a uint8 mask (255 = marker exclusion region, 0 = valid object region).

    When `calib` and `offset_mm != 0` are provided, projects the Z=0 (backing-plane)
    markers along camera rays onto the `offset_mm` plane so shifted background markers
    never contaminate elevated slice segmentation.
    """
    excl = np.zeros((height_px, width_px), dtype=np.uint8)
    S = spec.size_mm

    if calib is not None and abs(offset_mm) > 1e-6:
        # Project markers from all visible rig planes onto the target slice plane
        for m in spec.markers:
            if m.plane != plane:
                continue
            u0, u1 = m.u_min - pad_mm, m.u_min + m.size_mm + pad_mm
            v0, v1 = m.v_min - pad_mm, m.v_min + m.size_mm + pad_mm
            uv_quad = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)
            pts3d_base = plane_uv_to_3d(plane, uv_quad, offset_mm=0.0)
            img_pts, _ = cv2.projectPoints(pts3d_base, calib.rvec, calib.tvec, calib.K, calib.dist_coeffs)
            pts3d_off = image_points_to_plane_3d(
                img_pts.reshape(-1, 2), calib.K, calib.dist_coeffs, calib.rvec, calib.tvec, plane, offset_mm=offset_mm
            )
            uv_off = points_3d_to_plane_uv(plane, pts3d_off)
            px_poly = np.column_stack([
                np.round((uv_off[:, 0] + margin_mm) * px_per_mm),
                np.round(((S + margin_mm) - uv_off[:, 1]) * px_per_mm),
            ]).astype(np.int32)
            cv2.fillConvexPoly(excl, px_poly, 255)
        return excl

    for m in spec.markers_for_plane(plane):
        u0 = m.u_min - pad_mm
        u1 = m.u_min + m.size_mm + pad_mm
        v0 = m.v_min - pad_mm
        v1 = m.v_min + m.size_mm + pad_mm
        x0 = max(0, int(math.floor((u0 + margin_mm) * px_per_mm)))
        x1 = min(width_px, int(math.ceil((u1 + margin_mm) * px_per_mm)))
        y0 = max(0, int(math.floor(((S + margin_mm) - v1) * px_per_mm)))
        y1 = min(height_px, int(math.ceil(((S + margin_mm) - v0) * px_per_mm)))
        if x1 > x0 and y1 > y0:
            excl[y0:y1, x0:x1] = 255
    return excl


def segment_object(
    rectified_bgr: np.ndarray,
    spec: RigSpec,
    plane: PlaneName,
    px_per_mm: float,
    margin_mm: float = 0.0,
    empty_rectified_bgr: Optional[np.ndarray] = None,
    calib: Optional[CameraCalibration] = None,
    offset_mm: float = 0.0,
    roi_bounds_uv_mm: Optional[Tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Segment the physical object in an ortho-rectified view, ignoring ArUco marker strips."""
    h, w = rectified_bgr.shape[:2]
    excl_markers = build_marker_exclusion_mask(
        spec, plane, h, w, px_per_mm, margin_mm=margin_mm, pad_mm=2.5, calib=calib, offset_mm=offset_mm
    )
    excl = excl_markers.copy()
    if roi_bounds_uv_mm is not None:
        ru0, rv0, ru1, rv1 = roi_bounds_uv_mm
        S = spec.size_mm
        rx0 = max(0, int(math.floor((ru0 + margin_mm) * px_per_mm)))
        rx1 = min(w, int(math.ceil((ru1 + margin_mm) * px_per_mm)))
        ry0 = max(0, int(math.floor(((S + margin_mm) - rv1) * px_per_mm)))
        ry1 = min(h, int(math.ceil(((S + margin_mm) - rv0) * px_per_mm)))
        outside_roi = np.ones((h, w), dtype=bool)
        outside_roi[ry0:ry1, rx0:rx1] = False
        excl[outside_roi] = 255
    valid = (excl == 0)
    # Keep background color sampling strictly inside the clean [0, wz]^2 backing plane
    S = spec.size_mm
    inner_face = np.zeros((h, w), dtype=bool)
    ix0 = max(0, int(math.floor(margin_mm * px_per_mm)))
    ix1 = min(w, int(math.ceil((S + margin_mm) * px_per_mm)))
    iy0 = max(0, int(math.floor(margin_mm * px_per_mm)))
    iy1 = min(h, int(math.ceil((S + margin_mm) * px_per_mm)))
    inner_face[iy0:iy1, ix0:ix1] = True
    # Keep object segmentation on the calibrated [0, S]^2 plane while image canvas keeps [-margin, S+margin] uncropped
    excl[~inner_face] = 255
    valid = (excl == 0)
    valid_bg = (excl_markers == 0) & inner_face

    lab = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if empty_rectified_bgr is not None and empty_rectified_bgr.shape == rectified_bgr.shape:
        empty_lab = cv2.cvtColor(empty_rectified_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = lab - empty_lab
        de = np.sqrt(diff[..., 0] ** 2 + 1.4 * (diff[..., 1] ** 2 + diff[..., 2] ** 2))
        de_u8 = np.clip(de * 2.5, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(de_u8[valid], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_val = max(25.0, float(otsu_t))
        fg = ((de_u8 > thresh_val) & valid).astype(np.uint8) * 255
    else:
        # Estimate background color from outer clean strip near the marker band (always open unless rig full)
        S = spec.size_mm
        wz = spec.clean_workzone_mm
        sample_mask = np.zeros((h, w), dtype=bool)
        band_lo = max(0, int(round((wz - 12.0 + margin_mm) * px_per_mm)))
        band_hi = min(w, int(round((wz + margin_mm) * px_per_mm)))
        # Top clean band (v near wz) and right clean band (u near wz)
        y_top0 = max(0, int(round(((S + margin_mm) - wz) * px_per_mm)))
        y_top1 = min(h, int(round(((S + margin_mm) - (wz - 12.0)) * px_per_mm)))
        sample_mask[y_top0:y_top1, :band_hi] = True
        sample_mask[:, band_lo:band_hi] = True
        sample_mask &= valid_bg

        if np.count_nonzero(sample_mask) < 50:
            sample_mask = valid_bg

        bg_samples = lab[sample_mask]
        bg_med = np.median(bg_samples, axis=0)
        bg_mad = np.median(np.abs(bg_samples - bg_med), axis=0) + 2.0

        diff = lab - bg_med[None, None, :]
        # Weighted perceptual distance (slightly less weight on L to tolerate soft shadows)
        de = np.sqrt(0.65 * (diff[..., 0] ** 2) + 1.8 * (diff[..., 1] ** 2 + diff[..., 2] ** 2))
        noise_scale = float(np.sqrt(0.65 * bg_mad[0] ** 2 + 1.8 * (bg_mad[1] ** 2 + bg_mad[2] ** 2)))
        color_thr = max(14.0, min(42.0, noise_scale * 3.2))

        # Edge cue helps catch light parts on white paper
        gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 35, 110)
        edges_dil = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)

        fg_color = (de > color_thr) & valid
        # Suppress faint cast shadows and rig's own (u=0, v=0) corner seam crease shadows
        u0_px = int(round(margin_mm * px_per_mm))
        v0_px = int(round((spec.size_mm + margin_mm) * px_per_mm))
        seam_r = max(3, int(round(2.5 * px_per_mm)))
        seam_mask = np.zeros((h, w), dtype=bool)
        seam_mask[:, max(0, u0_px - seam_r) : min(w, u0_px + seam_r)] = True
        seam_mask[max(0, v0_px - seam_r) : min(h, v0_px + seam_r), :] = True
        chroma_shift = np.sqrt(diff[..., 1] ** 2 + diff[..., 2] ** 2)
        shadow_only = (diff[..., 0] < 0) & (diff[..., 0] > -40.0) & (chroma_shift < 8.5) & (edges_dil == 0)
        crease_shadow = seam_mask & (chroma_shift < 10.0) & (diff[..., 0] > -45.0)
        # Outside [0, S]^2 (on adjacent perpendicular walls when margin_mm > 0), require strong foreground contrast
        outside_wall_neutral = (~inner_face) & (de < max(color_thr * 1.6, 26.0))
        fg_init = (
            (fg_color & ~shadow_only & ~crease_shadow & ~outside_wall_neutral)
            | ((edges_dil > 0) & (de > color_thr * 0.65) & valid & inner_face & ~seam_mask)
        )

        # Clean up & run GrabCut refinement if we have both FG and BG pixels
        fg_u8 = fg_init.astype(np.uint8) * 255
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(px_per_mm * 0.8))),) * 2)
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k_close)

        n_fg = int(np.count_nonzero(fg_u8))
        n_bg = int(np.count_nonzero(valid & (fg_u8 == 0)))
        if n_fg > 100 and n_bg > 200 and n_fg < 0.85 * h * w:
            gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
            gc_mask[excl > 0] = cv2.GC_BGD
            gc_mask[(de < color_thr * 0.5) & (edges_dil == 0) & valid] = cv2.GC_BGD
            gc_mask[sample_mask & (fg_u8 == 0)] = cv2.GC_BGD
            gc_mask[fg_u8 > 0] = cv2.GC_PR_FGD
            # Strong color core -> definite FG
            core = (de > color_thr * 1.8) & valid & (fg_u8 > 0)
            if np.count_nonzero(core) > 40:
                gc_mask[core] = cv2.GC_FGD
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(rectified_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
                fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                fg[~valid] = 0
            except cv2.error:
                fg = fg_u8
        else:
            fg = fg_u8

    # Remove thin border lines/seam slivers (<= 1.0 mm wide) and tiny noise islands (< 9 mm^2)
    k_open_sz = max(3, int(round(px_per_mm * 1.0))) | 1
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)

    # Suppress 1.5 mm outer edge strip where adjacent rig walls meet frame boundary
    edge_px = max(2, int(round(1.5 * px_per_mm)))
    fg[:edge_px, :] = 0
    fg[:, -edge_px:] = 0

    min_area_px = max(36.0, (3.0 * px_per_mm) ** 2)
    wz_px_x0 = max(0, int(round(margin_mm * px_per_mm)))
    wz_px_x1 = int(round((spec.clean_workzone_mm + margin_mm) * px_per_mm))
    wz_px_y0 = int(round(((spec.size_mm + margin_mm) - spec.clean_workzone_mm) * px_per_mm))
    wz_px_y1 = min(h, int(round((spec.size_mm + margin_mm) * px_per_mm)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    clean_fg = np.zeros_like(fg)
    seam_sliver_px = max(4, int(round(3.5 * px_per_mm)))
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < min_area_px:
            continue
        x0_c = stats[lbl, cv2.CC_STAT_LEFT]
        y0_c = stats[lbl, cv2.CC_STAT_TOP]
        w_c = stats[lbl, cv2.CC_STAT_WIDTH]
        h_c = stats[lbl, cv2.CC_STAT_HEIGHT]
        # Reject narrow wall-crease slivers hugging u=0 or v=0
        if (abs(x0_c - wz_px_x0) <= 3 and w_c <= seam_sliver_px and h_c > w_c * 4) or (
            abs((y0_c + h_c) - wz_px_y1) <= 3 and h_c <= seam_sliver_px and w_c > h_c * 4
        ):
            continue
        # Require component to overlap the clean interior workzone [0, wz] x [0, wz]
        comp = (labels == lbl)
        if np.any(comp[wz_px_y0:wz_px_y1, wz_px_x0:wz_px_x1]):
            clean_fg[comp] = 255

    # Close small perimeter gaps
    k_final = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_fg = cv2.morphologyEx(clean_fg, cv2.MORPH_CLOSE, k_final)
    return clean_fg


def _px_to_mm_pts(pts_px: np.ndarray, S: float, px_per_mm: float, margin_mm: float) -> List[Tuple[float, float]]:
    pts = pts_px.reshape(-1, 2).astype(np.float64)
    u = pts[:, 0] / px_per_mm - margin_mm
    v = (S + margin_mm) - pts[:, 1] / px_per_mm
    return [(round(float(x), 3), round(float(y), 3)) for x, y in zip(u, v)]


def _refine_contour_subpixel(cnt_px: np.ndarray, grad_mag: np.ndarray) -> np.ndarray:
    """Refine integer contour vertices along their local outward normal using sub-pixel gradient peaks."""
    pts = cnt_px.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 5:
        return pts
    h, w = grad_mag.shape[:2]
    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)
    tang = next_pts - prev_pts
    t_len = np.hypot(tang[:, 0], tang[:, 1]) + 1e-6
    normals = np.column_stack([-tang[:, 1] / t_len, tang[:, 0] / t_len])

    offsets = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    refined = pts.copy()
    for i in range(n):
        sx = np.clip(pts[i, 0] + offsets * normals[i, 0], 0.0, w - 1.001)
        sy = np.clip(pts[i, 1] + offsets * normals[i, 1], 0.0, h - 1.001)
        x0 = np.floor(sx).astype(int)
        y0 = np.floor(sy).astype(int)
        fx = sx - x0
        fy = sy - y0
        vals = (
            (1 - fx) * (1 - fy) * grad_mag[y0, x0]
            + fx * (1 - fy) * grad_mag[y0, x0 + 1]
            + (1 - fx) * fy * grad_mag[y0 + 1, x0]
            + fx * fy * grad_mag[y0 + 1, x0 + 1]
        )
        k = int(np.argmax(vals))
        if vals[k] < 18.0:
            continue
        delta = offsets[k]
        if 0 < k < len(offsets) - 1:
            v_l, v_c, v_r = vals[k - 1], vals[k], vals[k + 1]
            denom = 2.0 * (v_l - 2.0 * v_c + v_r)
            if abs(denom) > 1e-6:
                sub = 0.5 * (v_l - v_r) / denom
                delta += float(np.clip(sub, -0.5, 0.5)) * 0.5
        refined[i] = pts[i] + float(np.clip(delta, -1.2, 1.2)) * normals[i]
    return refined


def _extract_cad_primitives(
    mask: np.ndarray,
    simplified_contours_mm: List[List[Tuple[float, float]]],
    bbox_mm: Dict[str, float],
    S: float,
    px_per_mm: float,
    margin_mm: float,
) -> Dict[str, Any]:
    """Fit engineering primitives (corner fillet radius, sloped segments, symmetry, step heights)."""
    if bbox_mm["width_mm"] <= 0 or bbox_mm["height_mm"] <= 0 or not simplified_contours_mm:
        return {}

    # 1. Mirror symmetry across bbox center along U and V
    x0 = max(0, int(round((bbox_mm["u_min_mm"] + margin_mm) * px_per_mm)))
    x1 = min(mask.shape[1], int(round((bbox_mm["u_max_mm"] + margin_mm) * px_per_mm)))
    y0 = max(0, int(round(((S + margin_mm) - bbox_mm["v_max_mm"]) * px_per_mm)))
    y1 = min(mask.shape[0], int(round(((S + margin_mm) - bbox_mm["v_min_mm"]) * px_per_mm)))
    u_sym_iou = 0.0
    v_sym_iou = 0.0
    if x1 > x0 + 4 and y1 > y0 + 4:
        roi = mask[y0:y1, x0:x1] > 0
        flip_u = np.fliplr(roi)
        flip_v = np.flipud(roi)
        u_sym_iou = float(np.count_nonzero(roi & flip_u) / max(1, np.count_nonzero(roi | flip_u)))
        v_sym_iou = float(np.count_nonzero(roi & flip_v) / max(1, np.count_nonzero(roi | flip_v)))

    # 2. Corner fillet radius from primary contour distance to 4 bbox corners
    main_poly = max(simplified_contours_mm, key=len)
    poly_arr = np.asarray(main_poly, dtype=np.float64)
    corners = [
        (bbox_mm["u_min_mm"], bbox_mm["v_min_mm"]),
        (bbox_mm["u_max_mm"], bbox_mm["v_min_mm"]),
        (bbox_mm["u_max_mm"], bbox_mm["v_max_mm"]),
        (bbox_mm["u_min_mm"], bbox_mm["v_max_mm"]),
    ]
    r_ests = []
    for cu, cv_pt in corners:
        d_min = float(np.min(np.hypot(poly_arr[:, 0] - cu, poly_arr[:, 1] - cv_pt)))
        if 0.2 <= d_min <= min(bbox_mm["width_mm"], bbox_mm["height_mm"]) * 0.25:
            r_ests.append(d_min / (math.sqrt(2.0) - 1.0))

    # 3. Sloped / chamfered segments (>= 2.5 mm, > 4 deg off orthogonal)
    slopes = []
    for i in range(len(poly_arr)):
        p0 = poly_arr[i]
        p1 = poly_arr[(i + 1) % len(poly_arr)]
        du, dv = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        length = math.hypot(du, dv)
        if length < 2.5:
            continue
        ang = abs(math.degrees(math.atan2(dv, du))) % 90.0
        if 4.0 <= ang <= 86.0:
            slopes.append({
                "start_mm": [round(float(p0[0]), 2), round(float(p0[1]), 2)],
                "end_mm": [round(float(p1[0]), 2), round(float(p1[1]), 2)],
                "length_mm": round(length, 2),
                "angle_from_horizontal_deg": round(abs(math.degrees(math.atan2(dv, du))), 1),
            })

    # 4. Horizontal step shelves along V (width transition peaks for auto-slicing)
    step_vs: List[float] = []
    if x1 > x0 + 4 and y1 > y0 + 12:
        row_widths_mm = np.sum(mask[y0:y1, x0:x1] > 0, axis=1).astype(np.float64) / px_per_mm
        # Smooth slightly and detect sharp width drops (> 1.5 mm change over 1 mm vertical)
        win = max(3, int(round(px_per_mm * 0.8)))
        if len(row_widths_mm) > win * 2:
            diffs = np.abs(row_widths_mm[win:] - row_widths_mm[:-win])
            for r_idx in range(1, len(diffs) - 1):
                if diffs[r_idx] > 1.5 and diffs[r_idx] >= diffs[r_idx - 1] and diffs[r_idx] >= diffs[r_idx + 1]:
                    v_mm = (S + margin_mm) - (y0 + r_idx + win * 0.5) / px_per_mm
                    if bbox_mm["v_min_mm"] + 2.0 < v_mm < bbox_mm["v_max_mm"] - 2.0:
                        if not any(abs(v_mm - prev) < 3.0 for prev in step_vs):
                            step_vs.append(round(float(v_mm), 1))

    return {
        "u_center_mm": round(0.5 * (bbox_mm["u_min_mm"] + bbox_mm["u_max_mm"]), 2),
        "v_center_mm": round(0.5 * (bbox_mm["v_min_mm"] + bbox_mm["v_max_mm"]), 2),
        "u_symmetry_iou": round(u_sym_iou, 3),
        "v_symmetry_iou": round(v_sym_iou, 3),
        "u_symmetric": u_sym_iou >= 0.90,
        "v_symmetric": v_sym_iou >= 0.90,
        "estimated_corner_radius_mm": round(float(np.median(r_ests)), 2) if r_ests else None,
        "sloped_segments": slopes[:10],
        "step_levels_v_mm": sorted(step_vs),
    }


def extract_view_features(
    rectified_bgr: np.ndarray,
    mask: np.ndarray,
    spec: RigSpec,
    plane: PlaneName,
    view: str,
    offset_mm: float,
    px_per_mm: float,
    margin_mm: float = 0.0,
) -> ViewFeatures:
    """Extract sub-pixel millimeter contours, bounding box, circular holes, and CAD primitives."""
    S = spec.size_mm
    gray_full = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
    gx_full = cv2.Sobel(gray_full, cv2.CV_64F, 1, 0, ksize=3)
    gy_full = cv2.Sobel(gray_full, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx_full, gy_full)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    outer_dense: List[List[Tuple[float, float]]] = []
    outer_simp: List[List[Tuple[float, float]]] = []
    holes: List[DetectedCircle] = []

    min_contour_px = max(20.0, (2.0 * px_per_mm) ** 2)
    min_hole_px = max(12.0, math.pi * (0.6 * px_per_mm) ** 2)

    all_u: List[float] = []
    all_v: List[float] = []

    if hierarchy is not None and len(contours) > 0:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours):
            area = float(cv2.contourArea(cnt))
            parent = int(hier[idx][3])
            if parent == -1:
                if area < min_contour_px:
                    continue
                eps_dense = max(0.5, 0.1 * px_per_mm)
                eps_simp = max(1.0, 0.25 * px_per_mm)
                c_dense = _refine_contour_subpixel(cv2.approxPolyDP(cnt, eps_dense, True), grad_mag)
                c_simp = _refine_contour_subpixel(cv2.approxPolyDP(cnt, eps_simp, True), grad_mag)
                pts_d = _px_to_mm_pts(c_dense, S, px_per_mm, margin_mm)
                pts_s = _px_to_mm_pts(c_simp, S, px_per_mm, margin_mm)
                outer_dense.append(pts_d)
                outer_simp.append(pts_s)
                for u, v in pts_d:
                    all_u.append(u)
                    all_v.append(v)
            else:
                # Internal hole in silhouette mask
                if area >= min_hole_px:
                    perim = float(cv2.arcLength(cnt, True))
                    circ = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
                    if circ >= 0.65 and len(cnt) >= 5:
                        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                        u_c = cx / px_per_mm - margin_mm
                        v_c = (S + margin_mm) - cy / px_per_mm
                        d_mm = (2.0 * radius) / px_per_mm
                        holes.append(
                            DetectedCircle(
                                u_mm=round(float(u_c), 2),
                                v_mm=round(float(v_c), 2),
                                diameter_mm=round(float(d_mm), 2),
                                circularity=round(float(circ), 3),
                            )
                        )

    # Also detect blind holes / circular features inside filled foreground via HoughCircles
    if all_u:
        gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
        erode_px = max(3, int(round(1.5 * px_per_mm)))
        inner_mask = cv2.erode(mask, np.ones((erode_px, erode_px), np.uint8))
        min_r = max(4, int(round(1.0 * px_per_mm)))
        max_r = max(min_r + 5, int(round(min(S * 0.25, 30.0) * px_per_mm)))
        circles = cv2.HoughCircles(
            gray_blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(10, int(round(5.0 * px_per_mm))),
            param1=100,
            param2=42,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            gx = cv2.Sobel(gray_blur, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_blur, cv2.CV_64F, 0, 1, ksize=3)
            thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
            cos_t = np.cos(thetas)
            sin_t = np.sin(thetas)
            yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
            for cx, cy, r in np.round(circles[0]).astype(int):
                if not (r + 2 <= cy < mask.shape[0] - r - 2 and r + 2 <= cx < mask.shape[1] - r - 2):
                    continue
                if inner_mask[cy, cx] == 0:
                    continue
                # Verify clear contrast between inner circle disk and surrounding annulus inside foreground
                dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
                inner_disk = dist2 <= (0.65 * r) ** 2
                annulus = (dist2 >= (1.15 * r) ** 2) & (dist2 <= (1.6 * r) ** 2) & (mask > 0)
                if np.count_nonzero(annulus) < 15:
                    continue
                med_in = float(np.median(gray[inner_disk]))
                med_out = float(np.median(gray[annulus]))
                if abs(med_in - med_out) < 24.0:
                    continue
                # Verify radial edge gradient consistency along circumference (+/-1 px tolerance for blur/rounding)
                best_align = np.zeros(len(thetas), dtype=np.float64)
                for dr in (-2, -1, 0, 1, 2):
                    rr = max(2, r + dr)
                    px_ring = np.clip(np.round(cx + rr * cos_t).astype(int), 0, mask.shape[1] - 1)
                    py_ring = np.clip(np.round(cy + rr * sin_t).astype(int), 0, mask.shape[0] - 1)
                    gxr = gx[py_ring, px_ring]
                    gyr = gy[py_ring, px_ring]
                    gmag = np.hypot(gxr, gyr)
                    ralign = np.abs((gxr * cos_t + gyr * sin_t) / (gmag + 1e-6))
                    ok_ring = (gmag > 18.0) & (ralign > 0.55)
                    best_align = np.maximum(best_align, ok_ring.astype(np.float64))
                if float(np.mean(best_align)) < 0.50:
                    continue
                u_c = cx / px_per_mm - margin_mm
                v_c = (S + margin_mm) - cy / px_per_mm
                d_mm = (2.0 * r) / px_per_mm
                dup = any(math.hypot(h.u_mm - u_c, h.v_mm - v_c) < max(2.0, d_mm * 0.4) for h in holes)
                if not dup:
                    holes.append(
                        DetectedCircle(
                            u_mm=round(float(u_c), 2),
                            v_mm=round(float(v_c), 2),
                            diameter_mm=round(float(d_mm), 2),
                            circularity=0.9,
                        )
                    )

    if all_u and all_v:
        u_min, u_max = min(all_u), max(all_u)
        v_min, v_max = min(all_v), max(all_v)
    else:
        u_min = u_max = v_min = v_max = 0.0

    bbox = {
        "u_min_mm": round(u_min, 2),
        "v_min_mm": round(v_min, 2),
        "u_max_mm": round(u_max, 2),
        "v_max_mm": round(v_max, 2),
        "width_mm": round(max(0.0, u_max - u_min), 2),
        "height_mm": round(max(0.0, v_max - v_min), 2),
    }

    primitives = _extract_cad_primitives(mask, outer_simp, bbox, S, px_per_mm, margin_mm)

    return ViewFeatures(
        plane=plane,
        view=view,
        offset_mm=offset_mm,
        px_per_mm=px_per_mm,
        rig_size_mm=S,
        bbox_mm=bbox,
        outer_contours_mm=outer_dense,
        simplified_contours_mm=outer_simp,
        holes_mm=holes,
        mask=mask,
        primitives=primitives,
    )


def render_annotated_ortho(
    rectified_bgr: np.ndarray,
    feat: ViewFeatures,
    margin_mm: float = 0.0,
) -> np.ndarray:
    """Render an annotated orthographic blueprint image with 10 mm grid, BBox, contours, and scale header."""
    img = rectified_bgr.copy()
    h, w = img.shape[:2]
    S = feat.rig_size_mm
    px_per_mm = feat.px_per_mm

    def uv_to_px(u: float, v: float) -> Tuple[int, int]:
        x = int(round((u + margin_mm) * px_per_mm))
        y = int(round(((S + margin_mm) - v) * px_per_mm))
        return x, y

    # Semi-transparent 10 mm coordinate grid
    overlay = img.copy()
    max_tick = int(math.floor(S))
    for mm_val in range(0, max_tick + 1, 10):
        is_major = (mm_val % 50 == 0)
        color = (180, 140, 60) if is_major else (200, 200, 200)
        thick = 2 if is_major else 1
        x, _ = uv_to_px(float(mm_val), 0.0)
        _, y = uv_to_px(0.0, float(mm_val))
        if 0 <= x < w:
            cv2.line(overlay, (x, 0), (x, h - 1), color, thick)
        if 0 <= y < h:
            cv2.line(overlay, (0, y), (w - 1, y), color, thick)
    img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)

    # Axis labels every 20 mm + bold (0,0) origin axes with coordinate labels
    ox0, oy0 = uv_to_px(0.0, 0.0)
    u_lbl, v_lbl = {"XY": ("+X", "+Y"), "XZ": ("+X", "+Z"), "YZ": ("+Y", "+Z")}[feat.plane]
    if 0 <= ox0 < w:
        cv2.line(img, (ox0, 0), (ox0, h - 1), (80, 120, 200), 1)
    if 0 <= oy0 < h:
        cv2.line(img, (0, oy0), (w - 1, oy0), (80, 120, 200), 1)
    if 15 <= ox0 < w - 55 and 25 <= oy0 < h - 15:
        cv2.putText(img, f"{u_lbl} ->", (ox0 + 6, oy0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 90, 160), 1)
        cv2.putText(img, f"^ {v_lbl}", (ox0 + 4, oy0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 90, 160), 1)

    for mm_val in range(0, max_tick + 1, 20):
        x, y0 = uv_to_px(float(mm_val), 0.0)
        x0, y = uv_to_px(0.0, float(mm_val))
        if 10 <= x < w - 20:
            cv2.putText(img, str(mm_val), (x + 2, min(h - 6, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 90, 160), 1)
        if 15 <= y < h - 10:
            cv2.putText(img, str(mm_val), (max(4, x0 + 3), y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 90, 160), 1)

    # Outer contour(s) in bright green
    for poly in feat.outer_contours_mm:
        if len(poly) >= 3:
            pts = np.array([uv_to_px(u, v) for u, v in poly], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, (0, 210, 0), 2)

    # Detected holes in cyan/magenta
    for hole in feat.holes_mm:
        cx, cy = uv_to_px(hole.u_mm, hole.v_mm)
        r_px = max(3, int(round((hole.diameter_mm / 2.0) * px_per_mm)))
        cv2.circle(img, (cx, cy), r_px, (255, 0, 200), 2)
        cv2.drawMarker(img, (cx, cy), (255, 0, 200), cv2.MARKER_CROSS, 10, 1)
        cv2.putText(
            img,
            f"D{hole.diameter_mm:.1f}",
            (cx + r_px + 3, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 0, 180),
            1,
        )

    # Bounding box in orange-red + dimension labels
    bb = feat.bbox_mm
    if bb["width_mm"] > 0 and bb["height_mm"] > 0:
        p0 = uv_to_px(bb["u_min_mm"], bb["v_max_mm"])
        p1 = uv_to_px(bb["u_max_mm"], bb["v_min_mm"])
        cv2.rectangle(img, p0, p1, (0, 100, 255), 2)
        cv2.putText(
            img,
            f"{bb['width_mm']:.1f} x {bb['height_mm']:.1f} mm",
            (p0[0], max(42, p0[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 80, 240),
            2,
        )

    # Header bar with scale info
    bar_h = 34
    out = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    out[:bar_h, :] = (28, 32, 38)
    out[bar_h:, :] = img
    axes_lbl = {"XY": "u=X, v=Y", "XZ": "u=X, v=Z", "YZ": "u=Y, v=Z"}[feat.plane]
    header = (
        f"VIEW: {feat.view.upper()} ({feat.plane}, {axes_lbl}) | "
        f"OFF={feat.offset_mm:.1f}mm | 1px={1.0/px_per_mm:.3f}mm ({px_per_mm:g}px/mm) | "
        f"BBOX={bb['width_mm']:.1f}x{bb['height_mm']:.1f}mm"
    )
    cv2.putText(out, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 245, 255), 1, cv2.LINE_AA)
    return out


def export_view_dxf(feat: ViewFeatures, out_path: str | Path) -> Path:
    """Export one orthographic view's contours, holes, and bbox in 1:1 mm DXF."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    doc.layers.add("OUTER_CONTOUR", color=3)
    doc.layers.add("SIMPLIFIED_CONTOUR", color=4)
    doc.layers.add("HOLES", color=6)
    doc.layers.add("BBOX", color=1)

    for poly in feat.outer_contours_mm:
        if len(poly) >= 3:
            msp.add_lwpolyline(poly, close=True, dxfattribs={"layer": "OUTER_CONTOUR"})
    for poly in feat.simplified_contours_mm:
        if len(poly) >= 3:
            msp.add_lwpolyline(poly, close=True, dxfattribs={"layer": "SIMPLIFIED_CONTOUR"})
    for hole in feat.holes_mm:
        msp.add_circle((hole.u_mm, hole.v_mm), radius=hole.diameter_mm / 2.0, dxfattribs={"layer": "HOLES"})

    bb = feat.bbox_mm
    if bb["width_mm"] > 0 and bb["height_mm"] > 0:
        rect = [
            (bb["u_min_mm"], bb["v_min_mm"]),
            (bb["u_max_mm"], bb["v_min_mm"]),
            (bb["u_max_mm"], bb["v_max_mm"]),
            (bb["u_min_mm"], bb["v_max_mm"]),
        ]
        msp.add_lwpolyline(rect, close=True, dxfattribs={"layer": "BBOX"})

    doc.saveas(str(out_path))
    return out_path


def export_view_svg(feat: ViewFeatures, out_path: str | Path) -> Path:
    """Export one orthographic view in exact 1:1 mm SVG."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    S = feat.rig_size_mm
    dwg = svgwrite.Drawing(str(out_path), size=(f"{S:.2f}mm", f"{S:.2f}mm"), viewBox=f"0 0 {S:.4f} {S:.4f}")
    g_outer = dwg.add(dwg.g(id="OUTER_CONTOUR", fill="none", stroke="#00AA00", stroke_width="0.3"))
    g_holes = dwg.add(dwg.g(id="HOLES", fill="none", stroke="#CC00CC", stroke_width="0.25"))
    g_bbox = dwg.add(dwg.g(id="BBOX", fill="none", stroke="#FF5500", stroke_width="0.2"))

    for poly in feat.simplified_contours_mm:
        if len(poly) >= 3:
            g_outer.add(dwg.polygon([(u, S - v) for u, v in poly]))
    for hole in feat.holes_mm:
        g_holes.add(dwg.circle(center=(hole.u_mm, S - hole.v_mm), r=hole.diameter_mm / 2.0))
    bb = feat.bbox_mm
    if bb["width_mm"] > 0 and bb["height_mm"] > 0:
        g_bbox.add(
            dwg.rect(
                insert=(bb["u_min_mm"], S - bb["v_max_mm"]),
                size=(bb["width_mm"], bb["height_mm"]),
            )
        )
    dwg.save()
    return out_path


def carve_visual_hull_stl(
    calibs_and_masks: List[Tuple[CameraCalibration, np.ndarray]],
    out_stl_path: str | Path,
    bounds_mm: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    voxel_step_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Carve a true-perspective 3D Visual Hull from calibrated views + 2D camera masks and save binary STL.

    Note: Masks passed here should be in the ORIGINAL camera image pixel coordinates,
    OR we project voxels to the ortho plane at offset=0? Wait: using original image masks
    via cv2.projectPoints(voxel_pts, rvec, tvec, K, dist) eliminates parallax completely!
    """
    (x0, y0, z0), (x1, y1, z1) = bounds_mm
    span_x = max(5.0, x1 - x0)
    span_y = max(5.0, y1 - y0)
    span_z = max(5.0, z1 - z0)
    max_span = max(span_x, span_y, span_z)

    if voxel_step_mm is None:
        voxel_step_mm = max(0.35, round(max_span / 110.0, 2))

    # Pad bounds slightly
    pad = voxel_step_mm * 2.0
    xs = np.arange(max(0.0, x0 - pad), x1 + pad, voxel_step_mm, dtype=np.float32)
    ys = np.arange(max(0.0, y0 - pad), y1 + pad, voxel_step_mm, dtype=np.float32)
    zs = np.arange(max(0.0, z0 - pad), z1 + pad, voxel_step_mm, dtype=np.float32)
    nx, ny, nz = len(xs), len(ys), len(zs)
    if nx == 0 or ny == 0 or nz == 0:
        return {"created": False, "reason": "Empty bounds"}

    # Build voxel center grid
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float64)
    occ_flat = np.ones(len(pts), dtype=bool)

    for calib, cam_mask in calibs_and_masks:
        active_idx = np.nonzero(occ_flat)[0]
        if len(active_idx) == 0:
            break
        active_pts = pts[active_idx]
        proj, _ = cv2.projectPoints(active_pts, calib.rvec, calib.tvec, calib.K, calib.dist_coeffs)
        uv = np.round(proj.reshape(-1, 2)).astype(np.int32)
        mh, mw = cam_mask.shape[:2]
        in_bounds = (uv[:, 0] >= 0) & (uv[:, 0] < mw) & (uv[:, 1] >= 0) & (uv[:, 1] < mh)
        keep = np.zeros(len(active_idx), dtype=bool)
        valid_u = uv[in_bounds, 0]
        valid_v = uv[in_bounds, 1]
        keep[in_bounds] = cam_mask[valid_v, valid_u] > 0
        occ_flat[active_idx] = keep

    occ = occ_flat.reshape(nx, ny, nz)
    n_occ = int(np.count_nonzero(occ))
    if n_occ == 0:
        return {"created": False, "reason": "Visual hull intersection is empty"}

    # Tight voxel bbox
    ix, iy, iz = np.nonzero(occ)
    hull_bbox = {
        "x_min_mm": round(float(xs[ix.min()] - voxel_step_mm * 0.5), 2),
        "x_max_mm": round(float(xs[ix.max()] + voxel_step_mm * 0.5), 2),
        "y_min_mm": round(float(ys[iy.min()] - voxel_step_mm * 0.5), 2),
        "y_max_mm": round(float(ys[iy.max()] + voxel_step_mm * 0.5), 2),
        "z_min_mm": round(float(zs[iz.min()] - voxel_step_mm * 0.5), 2),
        "z_max_mm": round(float(zs[iz.max()] + voxel_step_mm * 0.5), 2),
    }
    hull_bbox["size_x_mm"] = round(hull_bbox["x_max_mm"] - hull_bbox["x_min_mm"], 2)
    hull_bbox["size_y_mm"] = round(hull_bbox["y_max_mm"] - hull_bbox["y_min_mm"], 2)
    hull_bbox["size_z_mm"] = round(hull_bbox["z_max_mm"] - hull_bbox["z_min_mm"], 2)

    out_stl = _write_voxel_surface_stl(occ, xs, ys, zs, voxel_step_mm, Path(out_stl_path))
    volume_mm3 = round(float(n_occ * (voxel_step_mm ** 3)), 1)
    return {
        "created": True,
        "stl_path": str(out_stl),
        "voxel_step_mm": float(voxel_step_mm),
        "occupied_voxels": n_occ,
        "volume_mm3": volume_mm3,
        "hull_bbox_mm": hull_bbox,
    }


def _write_voxel_surface_stl(
    occ: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    step: float,
    out_path: Path,
) -> Path:
    """Vectorized watertight binary STL generator from 3D boolean occupancy grid."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = occ.shape
    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    h = step * 0.5

    tris: List[np.ndarray] = []

    def _emit_faces(mask_3d: np.ndarray, normal: Tuple[float, float, float], corners_rel: List[Tuple[float, float, float]]) -> None:
        idx = np.nonzero(mask_3d)
        if len(idx[0]) == 0:
            return
        cx = xs[idx[0]]
        cy = ys[idx[1]]
        cz = zs[idx[2]]
        pts = [np.stack([cx + dx, cy + dy, cz + dz], axis=1) for (dx, dy, dz) in corners_rel]
        n_arr = np.broadcast_to(np.array(normal, dtype=np.float32), (len(cx), 3))
        t1 = np.stack([n_arr, pts[0], pts[1], pts[2]], axis=1).astype(np.float32)
        t2 = np.stack([n_arr, pts[0], pts[2], pts[3]], axis=1).astype(np.float32)
        tris.append(t1)
        tris.append(t2)

    # +X, -X, +Y, -Y, +Z, -Z outward faces (CCW winding)
    _emit_faces(occ & ~padded[2:, 1:-1, 1:-1], (1, 0, 0), [(h, -h, -h), (h, h, -h), (h, h, h), (h, -h, h)])
    _emit_faces(occ & ~padded[:-2, 1:-1, 1:-1], (-1, 0, 0), [(-h, -h, h), (-h, h, h), (-h, h, -h), (-h, -h, -h)])
    _emit_faces(occ & ~padded[1:-1, 2:, 1:-1], (0, 1, 0), [(-h, h, -h), (-h, h, h), (h, h, h), (h, h, -h)])
    _emit_faces(occ & ~padded[1:-1, :-2, 1:-1], (0, -1, 0), [(-h, -h, h), (-h, -h, -h), (h, -h, -h), (h, -h, h)])
    _emit_faces(occ & ~padded[1:-1, 1:-1, 2:], (0, 0, 1), [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)])
    _emit_faces(occ & ~padded[1:-1, 1:-1, :-2], (0, 0, -1), [(-h, h, -h), (h, h, -h), (h, -h, -h), (-h, -h, -h)])

    all_tris = np.concatenate(tris, axis=0) if tris else np.zeros((0, 4, 3), dtype=np.float32)
    n_tris = len(all_tris)

    with open(out_path, "wb") as f:
        header = b"CornerScan Visual Hull STL (units: mm)".ljust(80, b"\x00")
        f.write(header)
        f.write(struct.pack("<I", n_tris))
        # Binary STL record: 12 float32 (normal + v1 + v2 + v3) + uint16 attr (50 bytes)
        dtype_stl = np.dtype([("vecs", "<f4", (4, 3)), ("attr", "<u2")])
        buf = np.zeros(n_tris, dtype=dtype_stl)
        buf["vecs"] = all_tris
        buf["attr"] = 0
        f.write(buf.tobytes())

    return out_path
