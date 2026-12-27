"""End-to-end multi-view object scanning pipeline (3-view and 6-view) with parallax correction and Visual Hull STL."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cv_pipeline import (
    CameraCalibration,
    bundle_adjust_calibrations,
    load_image_and_exif,
    rectify_plane,
    solve_camera_pose,
)
from .geometry import (
    ViewFeatures,
    build_marker_exclusion_mask,
    carve_visual_hull_stl,
    export_view_dxf,
    export_view_svg,
    extract_view_features,
    render_annotated_ortho,
    segment_object,
)
from .rig_spec import VIEW_TO_PLANE, PlaneName, ViewName, plane_uv_to_3d


def _warp_ortho_mask_to_camera(
    ortho_mask: np.ndarray,
    calib: CameraCalibration,
    plane: PlaneName,
    px_per_mm: float,
    margin_mm: float = 0.0,
) -> np.ndarray:
    """Project an ortho-space mask back into original camera pixels.

    Pixels outside [0, S]^2 on the plane or inside marker exclusion zones are set to 255
    (conservative non-carving) so markers and adjacent walls never carve valid 3D geometry.
    """
    S = calib.rig_spec.size_mm
    oh, ow = ortho_mask.shape[:2]
    excl = build_marker_exclusion_mask(calib.rig_spec, plane, oh, ow, px_per_mm, margin_mm=margin_mm, pad_mm=2.5)

    # Start conservative (255) everywhere in camera frame
    cam_mask = np.full((calib.image_height, calib.image_width), 255, dtype=np.uint8)

    # Map every camera pixel onto plane (u, v) by projecting plane grid? Even faster:
    # Build inverse mapping from camera pixels -> ortho pixels via homography or ray-plane intersection
    h_cam, w_cam = calib.image_height, calib.image_width
    # Subsample grid or compute directly on full image (vectorized)
    ys, xs = np.mgrid[0:h_cam, 0:w_cam]
    cam_pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64)

    if calib.homography_uv_to_img is not None and not calib.self_calibrated and plane == calib.primary_plane:
        H_inv = np.linalg.inv(calib.homography_uv_to_img)
        uv = cv2.perspectiveTransform(cam_pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    else:
        from .cv_pipeline import image_points_to_plane_3d
        from .rig_spec import points_3d_to_plane_uv

        pts3d = image_points_to_plane_3d(cam_pts, calib.K, calib.dist_coeffs, calib.rvec, calib.tvec, plane, 0.0)
        uv = points_3d_to_plane_uv(plane, pts3d)

    u = uv[:, 0].reshape(h_cam, w_cam)
    v = uv[:, 1].reshape(h_cam, w_cam)

    # Check inside clean inner rig face [0, S] x [0, S]
    in_face = (u >= 0.0) & (u <= S) & (v >= 0.0) & (v <= S)
    ox = np.clip(np.round((u + margin_mm) * px_per_mm).astype(np.int32), 0, ow - 1)
    oy = np.clip(np.round(((S + margin_mm) - v) * px_per_mm).astype(np.int32), 0, oh - 1)

    valid_non_marker = in_face & (excl[oy, ox] == 0)
    cam_mask[valid_non_marker] = ortho_mask[oy[valid_non_marker], ox[valid_non_marker]]
    return cam_mask


def _build_blueprint_sheet(annotated_images: List[Tuple[str, np.ndarray]], out_path: Path) -> Path:
    """Arrange annotated ortho views into a single side-by-side blueprint sheet at consistent scale."""
    if not annotated_images:
        return out_path

    # Grid layout: up to 3 columns
    n = len(annotated_images)
    cols = min(3, n)
    rows = math.ceil(n / cols)

    cell_h = max(img.shape[0] for _, img in annotated_images)
    cell_w = max(img.shape[1] for _, img in annotated_images)
    pad = 16

    sheet_w = cols * cell_w + (cols + 1) * pad
    sheet_h = rows * cell_h + (rows + 1) * pad
    sheet = np.full((sheet_h, sheet_w, 3), (242, 244, 247), dtype=np.uint8)

    for idx, (_, img) in enumerate(annotated_images):
        r = idx // cols
        c = idx % cols
        y0 = pad + r * (cell_h + pad)
        x0 = pad + c * (cell_w + pad)
        ih, iw = img.shape[:2]
        sheet[y0 : y0 + ih, x0 : x0 + iw] = img

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return out_path


def scan_object(
    views: Dict[str, str | Path],
    output_dir: str | Path,
    empty_views: Optional[Dict[str, str | Path]] = None,
    rig_size_mm: Optional[float] = None,
    px_per_mm: float = 10.0,
    margin_mm: float = 15.0,
    build_visual_hull: bool = True,
    voxel_step_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Run full calibration, ortho-rectification, contour/hole extraction, DXF/SVG, and Visual Hull STL.

    Args:
        views: Mapping of view role -> image path.
               Primary views: 'top' (XY), 'front' (XZ), 'side' (YZ).
               Optional extra/flipped views: 'bottom', 'back', 'left' (or any custom label).
        output_dir: Directory where ortho PNGs, DXF, SVG, STL, and measurements.json are written.
        empty_views: Optional mapping of view role -> empty rig photo for ultra-clean background subtraction.
        rig_size_mm: Optional rig inner size override (120, 200, 300, ...). Auto-detected if omitted.
        px_per_mm: Output scale of rectified images (default 10.0 px/mm -> 1 px = 0.1 mm).
        build_visual_hull: Whether to carve a 3D perspective Visual Hull STL from primary views.
        voxel_step_mm: Optional voxel resolution for STL carving.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    empty_views = empty_views or {}

    primary_role_map: Dict[str, Optional[ViewName]] = {
        "top": "top",
        "front": "front",
        "side": "side",
        "right": "side",
        # Flipped views: auto-detect whichever rig face they face during calibration
        "bottom": None,
        "back": None,
        "left": None,
    }

    calibrations: Dict[str, CameraCalibration] = {}
    loaded_bgrs: Dict[str, np.ndarray] = {}
    rectified_imgs: Dict[str, np.ndarray] = {}
    view_features: Dict[str, ViewFeatures] = {}
    view_reports: Dict[str, Any] = {}
    annotated_for_sheet: List[Tuple[str, np.ndarray]] = []
    cam_masks_for_hull: List[Tuple[CameraCalibration, np.ndarray]] = []

    # 1. Solve initial 3D pose per view, then jointly refine shared intrinsics via Bundle Adjustment
    for label, img_path in views.items():
        if not img_path:
            continue
        bgr, _ = load_image_and_exif(img_path)
        loaded_bgrs[label] = bgr
        expected = primary_role_map.get(label.lower())
        calibrations[label] = solve_camera_pose(
            img_path,
            bgr,
            expected_view=expected,
            rig_size_mm=rig_size_mm,
        )

    bundle_adjust_calibrations(calibrations)

    # 2. Rectify, segment, and extract sub-pixel contours + CAD primitives
    for label, calib in calibrations.items():
        bgr = loaded_bgrs[label]
        img_path = views[label]
        expected = primary_role_map.get(label.lower())

        # Optional empty reference image
        empty_rect = None
        if label in empty_views and empty_views[label]:
            ebgr, _ = load_image_and_exif(empty_views[label])
            e_calib = solve_camera_pose(empty_views[label], ebgr, expected_view=expected, rig_size_mm=calib.rig_spec.size_mm)
            empty_rect, _ = rectify_plane(
                ebgr, e_calib, plane=calib.primary_plane, offset_mm=0.0, px_per_mm=px_per_mm, margin_mm=margin_mm
            )

        rect_bgr, rect_meta = rectify_plane(
            bgr, calib, plane=calib.primary_plane, offset_mm=0.0, px_per_mm=px_per_mm, margin_mm=margin_mm
        )
        rectified_imgs[label] = rect_bgr

        mask = segment_object(
            rect_bgr,
            calib.rig_spec,
            calib.primary_plane,
            px_per_mm=px_per_mm,
            margin_mm=margin_mm,
            empty_rectified_bgr=empty_rect,
        )
        feat = extract_view_features(
            rect_bgr,
            mask,
            calib.rig_spec,
            calib.primary_plane,
            view=label,
            offset_mm=0.0,
            px_per_mm=px_per_mm,
            margin_mm=margin_mm,
        )
        view_features[label] = feat

        # Save raw scaled ortho (exact 1 px = 1/px_per_mm mm, no annotation overlay)
        raw_ortho_path = out_dir / f"ortho_{label}_raw.png"
        cv2.imwrite(str(raw_ortho_path), rect_bgr)

        # Save annotated ortho
        ann_img = render_annotated_ortho(rect_bgr, feat, margin_mm=margin_mm)
        ann_path = out_dir / f"ortho_{label}_annotated.png"
        cv2.imwrite(str(ann_path), ann_img)
        annotated_for_sheet.append((label, ann_img))

        # Save DXF & SVG
        dxf_path = export_view_dxf(feat, out_dir / f"view_{label}.dxf")
        svg_path = export_view_svg(feat, out_dir / f"view_{label}.svg")

        if label.lower() in ("top", "front", "side", "right"):
            cam_mask = _warp_ortho_mask_to_camera(
                mask, calib, calib.primary_plane, px_per_mm=px_per_mm, margin_mm=margin_mm
            )
            cam_masks_for_hull.append((calib, cam_mask))

        cam_pos = calib.camera_position_3d
        view_reports[label] = {
            "source_image": str(img_path),
            "plane": calib.primary_plane,
            "rig_tier": calib.rig_spec.tier_name,
            "rig_size_mm": calib.rig_spec.size_mm,
            "markers_detected": len(calib.detected_markers),
            "planes_visible": calib.planes_detected,
            "self_calibrated": calib.self_calibrated,
            "reprojection_rmse_px": round(calib.rmse_px, 3),
            "reprojection_rmse_mm": round(calib.rmse_mm, 3),
            "camera_position_mm": [round(float(v), 1) for v in cam_pos],
            "scale": {
                "px_per_mm": px_per_mm,
                "mm_per_px": round(1.0 / px_per_mm, 6),
                "image_size_px": [rect_meta["width_px"], rect_meta["height_px"]],
            },
            "bbox_on_backing_plane_mm": feat.bbox_mm,
            "primitives": feat.primitives or {},
            "holes": [
                {"u_mm": h.u_mm, "v_mm": h.v_mm, "diameter_mm": h.diameter_mm, "circularity": h.circularity}
                for h in feat.holes_mm
            ],
            "simplified_contours_mm": feat.simplified_contours_mm,
            "files": {
                "ortho_raw_png": str(raw_ortho_path),
                "ortho_annotated_png": str(ann_path),
                "dxf": str(dxf_path),
                "svg": str(svg_path),
            },
        }

    # Combine initial coarse 3D bounding box from backing-plane projections
    x_spans, y_spans, z_spans = [], [], []
    for label, feat in view_features.items():
        if label.lower() not in ("top", "front", "side", "right"):
            continue
        bb = feat.bbox_mm
        if bb["width_mm"] <= 0 or bb["height_mm"] <= 0:
            continue
        if feat.plane == "XY":
            x_spans.append((bb["u_min_mm"], bb["u_max_mm"]))
            y_spans.append((bb["v_min_mm"], bb["v_max_mm"]))
        elif feat.plane == "XZ":
            x_spans.append((bb["u_min_mm"], bb["u_max_mm"]))
            z_spans.append((bb["v_min_mm"], bb["v_max_mm"]))
        elif feat.plane == "YZ":
            y_spans.append((bb["u_min_mm"], bb["u_max_mm"]))
            z_spans.append((bb["v_min_mm"], bb["v_max_mm"]))

    S_ref = next(iter(calibrations.values())).rig_spec.size_mm if calibrations else 120.0
    coarse_x = (min(s[0] for s in x_spans), max(s[1] for s in x_spans)) if x_spans else (0.0, S_ref * 0.6)
    coarse_y = (min(s[0] for s in y_spans), max(s[1] for s in y_spans)) if y_spans else (0.0, S_ref * 0.6)
    coarse_z = (min(s[0] for s in z_spans), max(s[1] for s in z_spans)) if z_spans else (0.0, S_ref * 0.6)

    hull_result: Dict[str, Any] = {"created": False}
    if build_visual_hull and len(cam_masks_for_hull) >= 2:
        hull_result = carve_visual_hull_stl(
            cam_masks_for_hull,
            out_dir / "visual_hull.stl",
            bounds_mm=(
                (coarse_x[0], coarse_y[0], coarse_z[0]),
                (coarse_x[1], coarse_y[1], coarse_z[1]),
            ),
            voxel_step_mm=voxel_step_mm,
        )

    # Pass 2: Parallax-compensated outer-face projections using true Visual Hull / coarse extent
    final_bbox = hull_result.get("hull_bbox_mm") if hull_result.get("created") else {
        "x_min_mm": round(coarse_x[0], 2),
        "x_max_mm": round(coarse_x[1], 2),
        "y_min_mm": round(coarse_y[0], 2),
        "y_max_mm": round(coarse_y[1], 2),
        "z_min_mm": round(coarse_z[0], 2),
        "z_max_mm": round(coarse_z[1], 2),
        "size_x_mm": round(max(0.0, coarse_x[1] - coarse_x[0]), 2),
        "size_y_mm": round(max(0.0, coarse_y[1] - coarse_y[0]), 2),
        "size_z_mm": round(max(0.0, coarse_z[1] - coarse_z[0]), 2),
    }

    # For each primary view with depth > 3 mm, also produce an outer-face parallax-corrected ortho image
    for label in list(view_reports.keys()):
        if label.lower() not in ("top", "front", "side", "right"):
            continue
        calib = calibrations[label]
        plane = calib.primary_plane
        outer_offset = {"XY": final_bbox["z_max_mm"], "XZ": final_bbox["y_max_mm"], "YZ": final_bbox["x_max_mm"]}[plane]
        if outer_offset >= 3.0:
            bgr, _ = load_image_and_exif(views[label])
            rect_outer, _ = rectify_plane(
                bgr, calib, plane=plane, offset_mm=outer_offset, px_per_mm=px_per_mm, margin_mm=margin_mm
            )
            outer_raw_path = out_dir / f"ortho_{label}_outer_face.png"
            cv2.imwrite(str(outer_raw_path), rect_outer)
            bb0 = view_features[label].bbox_mm
            roi_uv = (
                max(-margin_mm, bb0["u_min_mm"] - 4.0),
                max(-margin_mm, bb0["v_min_mm"] - 4.0),
                min(calib.rig_spec.size_mm, bb0["u_max_mm"] + 4.0),
                min(calib.rig_spec.size_mm, bb0["v_max_mm"] + 4.0),
            )
            mask_outer = segment_object(
                rect_outer,
                calib.rig_spec,
                plane,
                px_per_mm=px_per_mm,
                margin_mm=margin_mm,
                calib=calib,
                offset_mm=outer_offset,
                roi_bounds_uv_mm=roi_uv,
            )
            feat_outer = extract_view_features(
                rect_outer,
                mask_outer,
                calib.rig_spec,
                plane,
                view=f"{label}_outer",
                offset_mm=outer_offset,
                px_per_mm=px_per_mm,
                margin_mm=margin_mm,
            )
            ann_outer = render_annotated_ortho(rect_outer, feat_outer, margin_mm=margin_mm)
            outer_ann_path = out_dir / f"ortho_{label}_outer_face_annotated.png"
            cv2.imwrite(str(outer_ann_path), ann_outer)
            view_reports[label]["outer_face_parallax_corrected"] = {
                "offset_mm": outer_offset,
                "bbox_mm": feat_outer.bbox_mm,
                "holes": [
                    {"u_mm": h.u_mm, "v_mm": h.v_mm, "diameter_mm": h.diameter_mm}
                    for h in feat_outer.holes_mm
                ],
                "ortho_raw_png": str(outer_raw_path),
                "ortho_annotated_png": str(outer_ann_path),
            }

    sheet_path = _build_blueprint_sheet(annotated_for_sheet, out_dir / "blueprint_sheet.png")

    # Auto Multi-Slice Stack: detect Z step shelves + mid-planes and generate parallax-free cross-section slices
    auto_slices: List[Dict[str, Any]] = []
    slice_imgs_for_sheet: List[Tuple[str, np.ndarray]] = []
    max_obj_span = max(final_bbox["size_x_mm"], final_bbox["size_y_mm"], final_bbox["size_z_mm"])
    if max_obj_span >= 4.0:
        slice_targets: List[Tuple[str, float]] = []
        # Gather step Z heights from front/side primitives + Z midpoint
        z_candidates: List[float] = []
        for l_step in ("front", "side"):
            if l_step in view_features and view_features[l_step].primitives:
                z_candidates.extend(view_features[l_step].primitives.get("step_levels_v_mm", []))
        if backing_z := max(0.0, coarse_z[1] - coarse_z[0]):
            if backing_z >= 6.0:
                z_candidates.append(round(backing_z * 0.5, 1))
        # Deduplicate Z slices within 2.5 mm and keep up to 2 on top
        chosen_z: List[float] = []
        for z_val in sorted(z_candidates):
            if 2.0 < z_val < S_ref - 5.0 and not any(abs(z_val - pz) < 2.5 for pz in chosen_z):
                chosen_z.append(z_val)
                if len(chosen_z) >= 2:
                    break
        if "top" in calibrations:
            for zv in chosen_z:
                slice_targets.append(("top", zv))
        if "front" in calibrations and (coarse_y[1] - coarse_y[0]) >= 4.0:
            slice_targets.append(("front", round(0.5 * (coarse_y[0] + coarse_y[1]), 1)))
        if "side" in calibrations and (coarse_x[1] - coarse_x[0]) >= 4.0:
            slice_targets.append(("side", round(0.5 * (coarse_x[0] + coarse_x[1]), 1)))

        crop_span_mm = min(S_ref + 2 * margin_mm, max(35.0, max_obj_span + 14.0 + margin_mm))
        crop_px = int(round(crop_span_mm * px_per_mm))
        for s_label, s_off in slice_targets:
            s_cal = calibrations[s_label]
            s_plane = s_cal.primary_plane
            s_rect, _ = rectify_plane(
                loaded_bgrs[s_label], s_cal, plane=s_plane, offset_mm=s_off, px_per_mm=px_per_mm, margin_mm=margin_mm
            )
            s_mask = segment_object(
                s_rect, s_cal.rig_spec, s_plane, px_per_mm=px_per_mm, margin_mm=margin_mm, calib=s_cal, offset_mm=s_off
            )
            s_feat = extract_view_features(
                s_rect, s_mask, s_cal.rig_spec, s_plane, f"{s_label}@{s_off:.1f}", s_off, px_per_mm, margin_mm=margin_mm
            )
            s_ann = render_annotated_ortho(s_rect, s_feat, margin_mm=margin_mm)
            s_tag = f"auto_slice_{s_label}_{s_off:.1f}".replace(".", "_")
            s_path = out_dir / f"{s_tag}.png"
            cv2.imwrite(str(s_path), s_ann)

            # Prepare zoomed cell for blueprint_slices_sheet if object is small
            if max_obj_span < 0.65 * S_ref:
                bar_h = 34
                body = s_ann[bar_h:, :]
                bh, bw = body.shape[:2]
                y0_c = max(0, bh - crop_px)
                x1_c = min(bw, crop_px)
                cropped_body = body[y0_c:bh, 0:x1_c]
                cell = np.zeros((cropped_body.shape[0] + bar_h, cropped_body.shape[1], 3), dtype=np.uint8)
                cell[:bar_h, :] = (28, 32, 38)
                cell[bar_h:, :] = cropped_body
                cv2.putText(
                    cell,
                    f"{s_label.upper()} SLICE @{s_off:.1f}mm ({s_plane})",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (240, 245, 255),
                    1,
                    cv2.LINE_AA,
                )
                slice_imgs_for_sheet.append((s_tag, cell))
            else:
                slice_imgs_for_sheet.append((s_tag, s_ann))

            auto_slices.append({
                "view": s_label,
                "plane": s_plane,
                "offset_mm": s_off,
                "bbox_mm": s_feat.bbox_mm,
                "primitives": s_feat.primitives or {},
                "annotated_png": str(s_path),
            })

    slices_sheet_path = (
        _build_blueprint_sheet(slice_imgs_for_sheet, out_dir / "blueprint_slices_sheet.png")
        if slice_imgs_for_sheet
        else None
    )

    # Save calibrations for offline CAD-to-Photo verification
    calibs_path = out_dir / "scan_calibrations.json"
    calibs_path.write_text(
        json.dumps({k: c.to_dict() for k, c in calibrations.items()}, indent=2),
        encoding="utf-8",
    )

    # Build zoomed blueprint around the object if it occupies < 65% of rig width
    zoom_sheet_path: Optional[Path] = None
    max_obj_span = max(
        final_bbox["size_x_mm"],
        final_bbox["size_y_mm"],
        final_bbox["size_z_mm"],
    )
    if 2.0 < max_obj_span < 0.65 * S_ref:
        zoom_imgs: List[Tuple[str, np.ndarray]] = []
        crop_span_mm = min(S_ref + 2 * margin_mm, max(35.0, max_obj_span + 12.0 + margin_mm))
        crop_px = int(round(crop_span_mm * px_per_mm))
        for label, ann_img in annotated_for_sheet:
            bar_h = 34
            body = ann_img[bar_h:, :]
            bh, bw = body.shape[:2]
            y0 = max(0, bh - crop_px)
            x1 = min(bw, crop_px)
            cropped_body = body[y0:bh, 0:x1]
            # Re-attach left part of header bar
            ch, cw = cropped_body.shape[:2]
            zoom_cell = np.zeros((ch + bar_h, cw, 3), dtype=np.uint8)
            zoom_cell[:bar_h, :] = (28, 32, 38)
            zoom_cell[bar_h:, :] = cropped_body
            bb = view_features[label].bbox_mm
            cv2.putText(
                zoom_cell,
                f"{label.upper()} ZOOM | 1px={1.0/px_per_mm:.3f}mm | {bb['width_mm']:.1f}x{bb['height_mm']:.1f}mm",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (240, 245, 255),
                1,
                cv2.LINE_AA,
            )
            zoom_imgs.append((label, zoom_cell))
        zoom_sheet_path = _build_blueprint_sheet(zoom_imgs, out_dir / "blueprint_zoom_sheet.png")

    summary: Dict[str, Any] = {
        "rig_size_mm": S_ref,
        "px_per_mm": px_per_mm,
        "mm_per_px": round(1.0 / px_per_mm, 6),
        "backing_plane_3d_bbox_mm": {
            "x_min_mm": round(coarse_x[0], 2),
            "x_max_mm": round(coarse_x[1], 2),
            "y_min_mm": round(coarse_y[0], 2),
            "y_max_mm": round(coarse_y[1], 2),
            "z_min_mm": round(coarse_z[0], 2),
            "z_max_mm": round(coarse_z[1], 2),
            "size_x_mm": round(max(0.0, coarse_x[1] - coarse_x[0]), 2),
            "size_y_mm": round(max(0.0, coarse_y[1] - coarse_y[0]), 2),
            "size_z_mm": round(max(0.0, coarse_z[1] - coarse_z[0]), 2),
        },
        "estimated_3d_bbox_mm": final_bbox,
        "visual_hull": hull_result,
        "blueprint_sheet_png": str(sheet_path),
        "blueprint_zoom_sheet_png": str(zoom_sheet_path) if zoom_sheet_path else None,
        "blueprint_slices_sheet_png": str(slices_sheet_path) if slices_sheet_path else None,
        "auto_slices": auto_slices,
        "calibrations_json": str(calibs_path),
        "views": view_reports,
    }

    report_path = out_dir / "measurements.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["measurements_json"] = str(report_path)
    return summary
