"""CAD-to-Photo overlay verification: projects a 3D STL model back onto original camera photos."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cv_pipeline import load_image_and_exif


def load_stl_triangles(stl_path: str | Path) -> np.ndarray:
    """Load binary or ASCII STL into shape (N, 3, 3) float64 vertex coordinates."""
    p = Path(stl_path)
    data = p.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Invalid STL file (too small): {p}")

    # Check if binary STL length matches 84 + 50 * n_tris
    n_tris = struct.unpack("<I", data[80:84])[0]
    if len(data) == 84 + 50 * n_tris:
        dtype_stl = np.dtype([("normal", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("attr", "<u2")])
        arr = np.frombuffer(data[84:], dtype=dtype_stl, count=n_tris)
        return arr["verts"].astype(np.float64)

    # Fallback ASCII STL parser
    tris: List[List[List[float]]] = []
    cur: List[List[float]] = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        s = line.strip().split()
        if len(s) == 4 and s[0].lower() == "vertex":
            cur.append([float(s[1]), float(s[2]), float(s[3])])
            if len(cur) == 3:
                tris.append(cur)
                cur = []
    return np.asarray(tris, dtype=np.float64)


def verify_cad_against_scan(
    scan_dir: str | Path,
    stl_path: str | Path,
    output_dir: Optional[str | Path] = None,
    translation_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """Project an STL model back onto all calibrated photos in `scan_dir` and measure silhouette match.

    Args:
        scan_dir: Output folder from `scan_object` containing `scan_calibrations.json` and `measurements.json`.
        stl_path: Path to CAD STL file (in mm, corner origin at (0, 0, 0)).
        output_dir: Output directory for overlay PNGs (defaults to `<scan_dir>/cad_verify`).
        translation_mm: Optional (dx, dy, dz) offset if the STL is shifted relative to (0, 0, 0).
    """
    sdir = Path(scan_dir)
    calibs_file = sdir / "scan_calibrations.json"
    meas_file = sdir / "measurements.json"
    if not calibs_file.is_file():
        raise FileNotFoundError(f"Missing scan_calibrations.json in {sdir}. Re-run corner-scan scan first.")

    calibs_data: Dict[str, Any] = json.loads(calibs_file.read_text(encoding="utf-8"))
    meas_data: Dict[str, Any] = json.loads(meas_file.read_text(encoding="utf-8")) if meas_file.is_file() else {}

    out_dir = Path(output_dir) if output_dir else (sdir / "cad_verify")
    out_dir.mkdir(parents=True, exist_ok=True)

    tris = load_stl_triangles(stl_path)
    if len(tris) == 0:
        raise ValueError(f"No triangles found in {stl_path}")

    shift = np.asarray(translation_mm, dtype=np.float64).reshape(1, 1, 3)
    tris = tris + shift

    # Deduplicate vertices for fast cv2.projectPoints
    flat_v = tris.reshape(-1, 3)
    uniq_v, inv_idx = np.unique(np.round(flat_v, 4), axis=0, return_inverse=True)

    # Estimate mesh bounds for mm-per-px scaling in camera view
    v_min = uniq_v.min(axis=0)
    v_max = uniq_v.max(axis=0)

    view_metrics: Dict[str, Any] = {}
    crops_for_sheet: List[np.ndarray] = []

    for label, cdict in calibs_data.items():
        img_path = cdict["image_path"]
        bgr, _ = load_image_and_exif(img_path)
        h, w = bgr.shape[:2]
        K = np.asarray(cdict["K"], dtype=np.float64)
        dist = np.asarray(cdict["dist_coeffs"], dtype=np.float64)
        rvec = np.asarray(cdict["rvec"], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(cdict["tvec"], dtype=np.float64).reshape(3, 1)

        proj_uniq, _ = cv2.projectPoints(uniq_v, rvec, tvec, K, dist)
        proj_tris = np.round(proj_uniq.reshape(-1, 2)[inv_idx].reshape(-1, 3, 2)).astype(np.int32)

        # Render projected CAD silhouette mask
        cad_mask = np.zeros((h, w), dtype=np.uint8)
        # Filter triangles inside frame
        in_frame = (
            (proj_tris[..., 0].max(axis=1) >= 0)
            & (proj_tris[..., 0].min(axis=1) < w)
            & (proj_tris[..., 1].max(axis=1) >= 0)
            & (proj_tris[..., 1].min(axis=1) < h)
        )
        vis_tris = proj_tris[in_frame]
        for tri in vis_tris:
            cv2.fillConvexPoly(cad_mask, tri, 255)

        cad_cnts, _ = cv2.findContours(cad_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ys, xs = np.nonzero(cad_mask)
        if len(xs) == 0:
            continue
        pad = max(50, int(round(0.25 * max(xs.max() - xs.min(), ys.max() - ys.min()))))
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad)

        # Approximate mm per pixel at object center distance
        R, _ = cv2.Rodrigues(rvec)
        center_3d = 0.5 * (v_min + v_max)
        z_cam = float((R @ center_3d.reshape(3, 1) + tvec)[2, 0])
        mm_per_cam_px = abs(z_cam) / float(K[0, 0]) if K[0, 0] > 1 else 0.1

        # Segment real object inside the cropped ROI for IoU comparison using GrabCut seeded by dilated CAD region
        crop_bgr = bgr[y0:y1, x0:x1].copy()
        crop_cad = cad_mask[y0:y1, x0:x1] > 0

        # Estimate photo background from outer 10px border of crop
        border = np.zeros(crop_cad.shape, dtype=bool)
        border[:10, :] = True
        border[-10:, :] = True
        border[:, :10] = True
        border[:, -10:] = True
        border &= ~cv2.dilate(crop_cad.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)

        iou = None
        mean_err_mm = None
        if np.count_nonzero(border) >= 40:
            lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            bg_med = np.median(lab[border], axis=0)
            de = np.sqrt(0.7 * (lab[..., 0] - bg_med[0]) ** 2 + 1.8 * ((lab[..., 1] - bg_med[1]) ** 2 + (lab[..., 2] - bg_med[2]) ** 2))
            gc = np.full(crop_cad.shape, cv2.GC_PR_BGD, dtype=np.uint8)
            gc[border] = cv2.GC_BGD
            eroded_cad = cv2.erode(crop_cad.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            if np.count_nonzero(eroded_cad) > 30:
                gc[eroded_cad & (de > 16.0)] = cv2.GC_FGD
            gc[(de > 20.0) & cv2.dilate(crop_cad.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)] = cv2.GC_PR_FGD
            try:
                bgd_m, fgd_m = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
                cv2.grabCut(crop_bgr, gc, None, bgd_m, fgd_m, 2, cv2.GC_INIT_WITH_MASK)
                photo_fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD))
                inter = np.count_nonzero(photo_fg & crop_cad)
                union = np.count_nonzero(photo_fg | crop_cad)
                if union > 0:
                    iou = round(float(inter / union), 4)
                    # Contour distance transform between CAD boundary and photo FG boundary
                    photo_edge = cv2.Canny((photo_fg.astype(np.uint8)) * 255, 50, 150)
                    cad_edge = cv2.Canny((crop_cad.astype(np.uint8)) * 255, 50, 150)
                    if np.any(photo_edge) and np.any(cad_edge):
                        dt = cv2.distanceTransform((photo_edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
                        mean_err_px = float(np.mean(dt[cad_edge > 0]))
                        mean_err_mm = round(mean_err_px * mm_per_cam_px, 2)
            except cv2.error:
                pass

        # Draw crisp overlay: semi-transparent cyan fill + bright neon-green CAD contour
        overlay = crop_bgr.copy()
        tint = np.zeros_like(crop_bgr)
        tint[crop_cad] = (255, 220, 40)
        overlay = cv2.addWeighted(overlay, 1.0, tint, 0.18, 0)
        shifted_cnts = [c - np.array([[[x0, y0]]]) for c in cad_cnts]
        cv2.drawContours(overlay, shifted_cnts, -1, (0, 255, 90), 2, cv2.LINE_AA)

        # Resize crop cleanly for uniform sheet
        target_h = 460
        scale_r = target_h / float(overlay.shape[0])
        overlay_r = cv2.resize(overlay, (max(100, int(round(overlay.shape[1] * scale_r))), target_h), interpolation=cv2.INTER_AREA)

        bar_h = 34
        panel = np.zeros((target_h + bar_h, overlay_r.shape[1], 3), dtype=np.uint8)
        panel[:bar_h, :] = (26, 30, 38)
        panel[bar_h:, :] = overlay_r
        iou_str = f"IoU={iou*100:.1f}%" if iou is not None else "IoU=N/A"
        err_str = f"EdgeErr={mean_err_mm:.2f}mm" if mean_err_mm is not None else ""
        cv2.putText(panel, f"{label.upper()} | {iou_str} {err_str}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 245, 255), 1, cv2.LINE_AA)

        ov_path = out_dir / f"overlay_{label}.png"
        cv2.imwrite(str(ov_path), panel)
        crops_for_sheet.append(panel)

        view_metrics[label] = {
            "silhouette_iou": iou,
            "mean_edge_error_mm": mean_err_mm,
            "overlay_png": str(ov_path),
        }

    sheet_path = out_dir / "cad_overlay_sheet.png"
    if crops_for_sheet:
        max_h = max(c.shape[0] for c in crops_for_sheet)
        pad_col = np.full((max_h, 12, 3), (242, 244, 247), dtype=np.uint8)
        row_items = []
        for idx, p_img in enumerate(crops_for_sheet):
            if idx > 0:
                row_items.append(pad_col)
            row_items.append(p_img)
        cv2.imwrite(str(sheet_path), cv2.hconcat(row_items))

    ious = [v["silhouette_iou"] for v in view_metrics.values() if v["silhouette_iou"] is not None]
    errs = [v["mean_edge_error_mm"] for v in view_metrics.values() if v["mean_edge_error_mm"] is not None]
    report = {
        "stl_path": str(stl_path),
        "stl_bbox_mm": {
            "min": [round(float(x), 2) for x in v_min],
            "max": [round(float(x), 2) for x in v_max],
            "size": [round(float(x), 2) for x in (v_max - v_min)],
        },
        "mean_silhouette_iou": round(float(np.mean(ious)), 4) if ious else None,
        "mean_edge_error_mm": round(float(np.mean(errs)), 2) if errs else None,
        "cad_overlay_sheet_png": str(sheet_path),
        "views": view_metrics,
    }
    (out_dir / "cad_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
