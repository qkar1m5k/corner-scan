"""MCP Server exposing CornerScan calibration rig generation, ortho-rectification, and 3D metrology tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from .cv_pipeline import (
    image_points_to_plane_3d,
    load_image_and_exif,
    rectify_plane,
    solve_camera_pose,
)
from .geometry import (
    export_view_dxf,
    export_view_svg,
    extract_view_features,
    render_annotated_ortho,
    segment_object,
)
from .rig_generator import generate_all_rigs
from .rig_spec import PlaneName
from .scanner import scan_object
from .verify_cad import verify_cad_against_scan

mcp = FastMCP("cornerScan")


@mcp.tool()
def generate_calibration_rig(
    output_dir: str = "./rigs",
    sizes_mm: Optional[List[float]] = None,
    thicknesses_mm: Optional[List[float]] = None,
) -> str:
    """Generate printable 1:1 A4 PDFs and laser-cuttable/engravable DXF + SVG files for 3-wall calibration corners.

    Args:
        output_dir: Directory where rig files are saved.
        sizes_mm: Inner sizes in mm (defaults to [120, 200, 300]).
        thicknesses_mm: Plywood thicknesses in mm for finger-joint laser DXF/SVG (defaults to [3.0, 4.0]).
    """
    res = generate_all_rigs(
        output_dir=output_dir,
        sizes_mm=sizes_mm or [120.0, 200.0, 300.0],
        thicknesses_mm=thicknesses_mm or [3.0, 4.0],
    )
    return json.dumps(res, indent=2, ensure_ascii=False)


@mcp.tool()
def scan_object_views(
    output_dir: str,
    top_photo: Optional[str] = None,
    front_photo: Optional[str] = None,
    side_photo: Optional[str] = None,
    bottom_photo: Optional[str] = None,
    back_photo: Optional[str] = None,
    left_photo: Optional[str] = None,
    empty_top_photo: Optional[str] = None,
    empty_front_photo: Optional[str] = None,
    empty_side_photo: Optional[str] = None,
    rig_size_mm: Optional[float] = None,
    px_per_mm: float = 10.0,
    build_visual_hull: bool = True,
) -> str:
    """Calibrate camera poses, ortho-rectify photos to exact px=mm scale, compensate parallax, and export DXF/SVG/STL/JSON.

    Args:
        output_dir: Directory where all output artifacts (ortho PNGs, blueprint_sheet.png, DXF, SVG, visual_hull.stl, measurements.json) are written.
        top_photo: Path to Top view photo (looking down at XY floor).
        front_photo: Path to Front view photo (looking at XZ back wall).
        side_photo: Path to Side view photo (looking at YZ left wall).
        bottom_photo: Optional flipped Bottom view photo.
        back_photo: Optional flipped Back view photo.
        left_photo: Optional flipped Left view photo.
        empty_top_photo: Optional empty-rig Top reference photo for clean background subtraction.
        empty_front_photo: Optional empty-rig Front reference photo.
        empty_side_photo: Optional empty-rig Side reference photo.
        rig_size_mm: Optional inner corner size in mm (auto-detected from ArUco IDs if omitted).
        px_per_mm: Output scale in pixels per mm (default 10.0 -> 1 px = 0.1 mm).
        build_visual_hull: Carve perspective-true 3D Visual Hull STL from primary views.
    """
    views: Dict[str, str] = {}
    for k, v in (
        ("top", top_photo),
        ("front", front_photo),
        ("side", side_photo),
        ("bottom", bottom_photo),
        ("back", back_photo),
        ("left", left_photo),
    ):
        if v:
            views[k] = v

    if not views:
        return json.dumps({"error": "At least one photo path (top_photo, front_photo, or side_photo) is required."})

    empty_views: Dict[str, str] = {}
    if empty_top_photo:
        empty_views["top"] = empty_top_photo
    if empty_front_photo:
        empty_views["front"] = empty_front_photo
    if empty_side_photo:
        empty_views["side"] = empty_side_photo

    res = scan_object(
        views=views,
        output_dir=output_dir,
        empty_views=empty_views,
        rig_size_mm=rig_size_mm,
        px_per_mm=px_per_mm,
        build_visual_hull=build_visual_hull,
    )
    return json.dumps(res, indent=2, ensure_ascii=False)


@mcp.tool()
def rectify_view_at_plane(
    photo_path: str,
    output_dir: str,
    offset_mm: float = 0.0,
    plane: Optional[PlaneName] = None,
    rig_size_mm: Optional[float] = None,
    px_per_mm: float = 10.0,
) -> str:
    """Re-rectify one photo onto a parallel plane at `offset_mm` from the rig wall/floor to eliminate parallax on elevated ledges/surfaces.

    Args:
        photo_path: Input camera photo.
        output_dir: Output directory for rectified PNGs and DXF.
        offset_mm: Normal distance in mm from the backing plane toward the camera (e.g., Z=18.5 for a shelf/PCB surface).
        plane: Target plane ('XY', 'XZ', 'YZ'); inferred automatically if omitted.
        rig_size_mm: Optional rig size override in mm.
        px_per_mm: Scale in pixels per mm (default 10.0).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bgr, _ = load_image_and_exif(photo_path)
    calib = solve_camera_pose(photo_path, bgr, rig_size_mm=rig_size_mm)
    target_plane = plane or calib.primary_plane

    rect, meta = rectify_plane(bgr, calib, plane=target_plane, offset_mm=offset_mm, px_per_mm=px_per_mm)
    mask = segment_object(rect, calib.rig_spec, target_plane, px_per_mm=px_per_mm, calib=calib, offset_mm=offset_mm)
    feat = extract_view_features(
        rect, mask, calib.rig_spec, target_plane, view=f"slice_{target_plane}", offset_mm=offset_mm, px_per_mm=px_per_mm
    )
    ann = render_annotated_ortho(rect, feat)

    tag = f"{target_plane}_off{offset_mm:.1f}".replace(".", "_")
    raw_p = out_dir / f"slice_{tag}_raw.png"
    ann_p = out_dir / f"slice_{tag}_annotated.png"
    dxf_p = export_view_dxf(feat, out_dir / f"slice_{tag}.dxf")
    svg_p = export_view_svg(feat, out_dir / f"slice_{tag}.svg")
    cv2.imwrite(str(raw_p), rect)
    cv2.imwrite(str(ann_p), ann)

    return json.dumps(
        {
            "meta": meta,
            "reprojection_rmse_mm": round(calib.rmse_mm, 3),
            "bbox_mm": feat.bbox_mm,
            "holes": [h.__dict__ for h in feat.holes_mm],
            "simplified_contours_mm": feat.simplified_contours_mm,
            "files": {
                "raw_png": str(raw_p),
                "annotated_png": str(ann_p),
                "dxf": str(dxf_p),
                "svg": str(svg_p),
            },
        },
        indent=2,
        ensure_ascii=False,
    )


@mcp.tool()
def measure_photo_points(
    photo_path: str,
    points_px: List[List[float]],
    offset_mm: float = 0.0,
    plane: Optional[PlaneName] = None,
    rig_size_mm: Optional[float] = None,
) -> str:
    """Convert raw camera pixel coordinates [x, y] into exact 3D millimeter coordinates (X, Y, Z) on a target plane, plus pairwise distances.

    Args:
        photo_path: Input camera photo.
        points_px: List of [x, y] pixel coordinates in the photo.
        offset_mm: Normal plane offset in mm (default 0.0).
        plane: Target plane ('XY', 'XZ', 'YZ'); inferred automatically if omitted.
        rig_size_mm: Optional rig size override in mm.
    """
    bgr, _ = load_image_and_exif(photo_path)
    calib = solve_camera_pose(photo_path, bgr, rig_size_mm=rig_size_mm)
    target_plane = plane or calib.primary_plane
    pts_arr = np.asarray(points_px, dtype=np.float64)
    pts_3d = image_points_to_plane_3d(
        pts_arr, calib.K, calib.dist_coeffs, calib.rvec, calib.tvec, target_plane, offset_mm=offset_mm
    )

    coords = [
        {"px": [float(p[0]), float(p[1])], "mm_3d": [round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)]}
        for p, c in zip(pts_arr, pts_3d)
    ]
    distances = []
    for i in range(len(pts_3d) - 1):
        d = float(np.linalg.norm(pts_3d[i + 1] - pts_3d[i]))
        distances.append({"from_index": i, "to_index": i + 1, "distance_mm": round(d, 3)})

    return json.dumps(
        {
            "plane": target_plane,
            "offset_mm": offset_mm,
            "reprojection_rmse_mm": round(calib.rmse_mm, 3),
            "points": coords,
            "consecutive_distances": distances,
        },
        indent=2,
        ensure_ascii=False,
    )


@mcp.tool()
def verify_cad_overlay(
    scan_dir: str,
    stl_path: str,
    output_dir: Optional[str] = None,
    translation_mm: Optional[List[float]] = None,
) -> str:
    """Project a built 3D CAD STL model back onto all original camera photos to verify contour/fit accuracy.

    Args:
        scan_dir: Output folder produced by `scan_object_views` (containing `scan_calibrations.json`).
        stl_path: Path to the exported CAD `.stl` file (in mm, corner origin `(0, 0, 0)`).
        output_dir: Optional output directory for overlay PNGs (defaults to `<scan_dir>/cad_verify`).
        translation_mm: Optional `[dx, dy, dz]` offset in mm if the CAD model is shifted from `(0, 0, 0)`.
    """
    shift = tuple(float(v) for v in translation_mm[:3]) if translation_mm and len(translation_mm) >= 3 else (0.0, 0.0, 0.0)
    res = verify_cad_against_scan(scan_dir=scan_dir, stl_path=stl_path, output_dir=output_dir, translation_mm=shift)
    return json.dumps(res, indent=2, ensure_ascii=False)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
