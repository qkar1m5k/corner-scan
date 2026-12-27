"""End-to-end metrology and pipeline validation using synthetic distorted 3D camera renders."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from corner_scan.mcp_server import (
    generate_calibration_rig,
    measure_photo_points,
    rectify_view_at_plane,
    scan_object_views,
    verify_cad_overlay,
)
from corner_scan.rig_generator import marker_black_cell_quads_panel
from corner_scan.rig_spec import PlaneName, build_rig_spec, plane_uv_to_3d


def _look_at_rt(cam_pos: np.ndarray, target: np.ndarray, world_up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build OpenCV (rvec, tvec) for camera at cam_pos looking at target with world_up."""
    z_cam = target - cam_pos
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, world_up)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # points down in image
    R = np.stack([x_cam, y_cam, z_cam], axis=0)
    tvec = (-R @ cam_pos).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    return rvec, tvec


def _render_synthetic_rig_photo(
    out_path: Path,
    cam_pos: np.ndarray,
    target: np.ndarray,
    world_up: np.ndarray,
    obj_dims: Tuple[float, float, float] = (64.0, 48.0, 32.0),
    k1: float = -0.14,
) -> None:
    """Render a realistic distorted 1600x1200 smartphone photo of the 3-wall rig + test block with holes."""
    W, H = 1600, 1200
    f = 1550.0
    K = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rvec, tvec = _look_at_rt(cam_pos, target, world_up)

    img = np.full((H, W, 3), (236, 232, 224), dtype=np.uint8)
    spec = build_rig_spec(120.0)
    S = spec.size_mm

    def proj(pts3d: np.ndarray) -> np.ndarray:
        p, _ = cv2.projectPoints(pts3d.astype(np.float64), rvec, tvec, K, dist)
        return np.round(p.reshape(-1, 2)).astype(np.int32)

    # Draw 3 light-toned rig walls (XY, XZ, YZ) with slight shading difference
    wall_colors = {"XY": (246, 245, 242), "XZ": (235, 234, 230), "YZ": (225, 224, 220)}
    for plane in ("XY", "XZ", "YZ"):
        quad_uv = np.array([[0, 0], [S, 0], [S, S], [0, S]], dtype=np.float64)
        pts_px = proj(plane_uv_to_3d(plane, quad_uv, 0.0))
        cv2.fillConvexPoly(img, pts_px, wall_colors[plane])
        cv2.polylines(img, [pts_px], True, (180, 180, 180), 1)

        # Draw ArUco markers on this wall using physical unmirrored panel coordinates
        for marker in spec.markers_for_plane(plane):
            for cell_px_2d in marker_black_cell_quads_panel(marker, S):
                if plane == "XZ":
                    pts3 = np.column_stack([S - cell_px_2d[:, 0], np.zeros(len(cell_px_2d)), cell_px_2d[:, 1]])
                else:
                    pts3 = plane_uv_to_3d(plane, cell_px_2d, 0.0)
                cell_px = proj(pts3)
                cv2.fillConvexPoly(img, cell_px, (18, 18, 18))

    # Draw 3D test block [0..ox] x [0..oy] x [0..oz] with painter's sort by face center distance
    ox, oy, oz = obj_dims
    faces = [
        ("top", np.array([[0, 0, oz], [ox, 0, oz], [ox, oy, oz], [0, oy, oz]]), (190, 120, 45)),
        ("front", np.array([[0, oy, 0], [0, oy, oz], [ox, oy, oz], [ox, oy, 0]]), (165, 98, 35)),
        ("right", np.array([[ox, 0, 0], [ox, oy, 0], [ox, oy, oz], [ox, 0, oz]]), (140, 82, 28)),
    ]
    faces.sort(key=lambda item: float(np.linalg.norm(item[1].mean(axis=0) - cam_pos)), reverse=True)
    for fname, pts3, col in faces:
        # Only draw faces facing the camera
        center = pts3.mean(axis=0)
        v1 = pts3[1] - pts3[0]
        v2 = pts3[2] - pts3[0]
        normal = np.cross(v1, v2)
        if np.dot(normal, cam_pos - center) > 0:
            cv2.fillConvexPoly(img, proj(pts3), col)
            cv2.polylines(img, [proj(pts3)], True, (70, 40, 15), 2)

            # Draw dark hole circles on top (Z=oz) and front (Y=oy) faces
            thetas = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            if fname == "top":
                r_h = 6.0  # D=12.0 mm at (32, 24, oz)
                hx = 32.0 + r_h * np.cos(thetas)
                hy = 24.0 + r_h * np.sin(thetas)
                hz = np.full_like(hx, oz)
                cv2.fillPoly(img, [proj(np.stack([hx, hy, hz], axis=1))], (30, 25, 22))
            elif fname == "front":
                r_h = 4.0  # D=8.0 mm at (48, oy, 16)
                hx = 48.0 + r_h * np.cos(thetas)
                hy = np.full_like(hx, oy)
                hz = 16.0 + r_h * np.sin(thetas)
                cv2.fillPoly(img, [proj(np.stack([hx, hy, hz], axis=1))], (30, 25, 22))

    cv2.imwrite(str(out_path), img)


def run_tests() -> None:
    work = Path("/Users/qkar1m5k/Gemini/corner_scan/tests/tmp_e2e")
    work.mkdir(parents=True, exist_ok=True)

    # 1. Verify rig generation tool
    rig_res = json.loads(generate_calibration_rig(str(work / "rigs_test"), sizes_mm=[120.0], thicknesses_mm=[3.0]))
    assert len(rig_res["dxf"]) == 1 and Path(rig_res["dxf"][0]).exists()
    assert len(rig_res["svg"]) == 1 and Path(rig_res["svg"][0]).exists()
    assert len(rig_res["pdf"]) == 1 and Path(rig_res["pdf"][0]).exists()

    # 2. Render 3 distorted perspective views of 64 x 48 x 32 mm block
    top_p = work / "photo_top.png"
    front_p = work / "photo_front.png"
    side_p = work / "photo_side.png"

    _render_synthetic_rig_photo(
        top_p,
        cam_pos=np.array([72.0, 68.0, 275.0]),
        target=np.array([56.0, 56.0, 0.0]),
        world_up=np.array([0.0, 1.0, 0.0]),
    )
    _render_synthetic_rig_photo(
        front_p,
        cam_pos=np.array([70.0, 275.0, 68.0]),
        target=np.array([56.0, 0.0, 56.0]),
        world_up=np.array([0.0, 0.0, 1.0]),
    )
    _render_synthetic_rig_photo(
        side_p,
        cam_pos=np.array([275.0, 70.0, 68.0]),
        target=np.array([0.0, 56.0, 56.0]),
        world_up=np.array([0.0, 0.0, 1.0]),
    )

    # 3. Run full MCP scan_object_views
    scan_out = work / "scan_out"
    res = json.loads(
        scan_object_views(
            output_dir=str(scan_out),
            top_photo=str(top_p),
            front_photo=str(front_p),
            side_photo=str(side_p),
            px_per_mm=10.0,
            build_visual_hull=True,
        )
    )

    print("=== SCAN SUMMARY ===")
    print("Rig size detected:", res["rig_size_mm"])
    print("3D BBox (mm):", json.dumps(res["estimated_3d_bbox_mm"]))
    for vname, vinfo in res["views"].items():
        print(
            f"  View {vname}: plane={vinfo['plane']}, markers={vinfo['markers_detected']}, "
            f"self_cal={vinfo['self_calibrated']}, rmse_mm={vinfo['reprojection_rmse_mm']}, "
            f"backing_bbox={vinfo['bbox_on_backing_plane_mm']}"
        )
        if "outer_face_parallax_corrected" in vinfo:
            print(
                f"    outer_face(off={vinfo['outer_face_parallax_corrected']['offset_mm']}): "
                f"bbox={vinfo['outer_face_parallax_corrected']['bbox_mm']}, "
                f"holes={vinfo['outer_face_parallax_corrected']['holes']}"
            )

    assert res["rig_size_mm"] == 120.0
    for vname in ("top", "front", "side"):
        assert res["views"][vname]["reprojection_rmse_mm"] < 0.35, f"High RMSE on {vname}"
        assert Path(res["views"][vname]["files"]["dxf"]).exists()
        assert Path(res["views"][vname]["files"]["svg"]).exists()
        assert Path(res["views"][vname]["files"]["ortho_annotated_png"]).exists()

    # Verify backing-plane primary dimensions match 64 x 48 x 32 mm within <= 1.0 mm
    top_bb = res["views"]["top"]["bbox_on_backing_plane_mm"]
    front_bb = res["views"]["front"]["bbox_on_backing_plane_mm"]
    side_bb = res["views"]["side"]["bbox_on_backing_plane_mm"]
    assert abs(top_bb["width_mm"] - 64.0) <= 1.0 and abs(top_bb["height_mm"] - 48.0) <= 1.0
    assert abs(front_bb["width_mm"] - 64.0) <= 1.0 and abs(front_bb["height_mm"] - 32.0) <= 1.0
    assert abs(side_bb["width_mm"] - 48.0) <= 1.0 and abs(side_bb["height_mm"] - 32.0) <= 1.0

    # Verify Visual Hull 3D bounding box (perspective 3-cone intersection has <= 2.5 mm front-corner overhang)
    bb = res["estimated_3d_bbox_mm"]
    err_x = abs(bb["size_x_mm"] - 64.0)
    err_y = abs(bb["size_y_mm"] - 48.0)
    err_z = abs(bb["size_z_mm"] - 32.0)
    print(f"3D Hull BBox Errors (mm): dX={err_x:.2f}, dY={err_y:.2f}, dZ={err_z:.2f}")
    assert err_x <= 2.5 and err_y <= 2.5 and err_z <= 2.5, f"BBox error too high: {bb}"

    # Verify STL header & triangle count
    stl_path = Path(res["visual_hull"]["stl_path"])
    assert stl_path.exists()
    with open(stl_path, "rb") as f:
        f.read(80)
        n_tris = struct.unpack("<I", f.read(4))[0]
    assert n_tris > 100, f"Too few STL triangles: {n_tris}"
    print(f"Visual Hull STL triangles: {n_tris}, volume: {res['visual_hull']['volume_mm3']} mm^3 (true: {64*48*32})")

    # Verify parallax-corrected outer face detected the top D=12.0 mm hole accurately!
    top_outer = res["views"]["top"]["outer_face_parallax_corrected"]
    assert any(
        abs(h["u_mm"] - 32.0) < 1.0 and abs(h["v_mm"] - 24.0) < 1.0 and abs(h["diameter_mm"] - 12.0) < 1.0
        for h in top_outer["holes"]
    ), f"Top outer hole mismatch: {top_outer['holes']}"

    # 4. Verify rectify_view_at_plane at Z=32.0 mm explicitly
    slice_res = json.loads(
        rectify_view_at_plane(photo_path=str(top_p), output_dir=str(scan_out / "slices"), offset_mm=32.0, plane="XY")
    )
    print("Slice at Z=32.0 bbox:", slice_res["bbox_mm"], "holes:", slice_res["holes"])
    assert any(
        abs(h["u_mm"] - 32.0) < 0.8 and abs(h["v_mm"] - 24.0) < 0.8 and abs(h["diameter_mm"] - 12.0) < 0.8
        for h in slice_res["holes"]
    )
    assert 63.5 <= slice_res["bbox_mm"]["width_mm"] <= 66.0
    assert 47.5 <= slice_res["bbox_mm"]["height_mm"] <= 51.5

    # 5. Verify measure_photo_points at known corner (64, 48, 32) in top photo
    rvec, tvec = _look_at_rt(np.array([72.0, 68.0, 275.0]), np.array([56.0, 56.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    K_true = np.array([[1550.0, 0.0, 800.0], [0.0, 1550.0, 600.0], [0.0, 0.0, 1.0]])
    px_gt, _ = cv2.projectPoints(np.array([[0.0, 0.0, 32.0], [64.0, 48.0, 32.0]]), rvec, tvec, K_true, np.array([-0.14, 0.0, 0.0, 0.0, 0.0]))
    pts_res = json.loads(measure_photo_points(str(top_p), px_gt.reshape(-1, 2).tolist(), offset_mm=32.0, plane="XY"))
    d_diag = pts_res["consecutive_distances"][0]["distance_mm"]
    true_diag = float(np.hypot(64.0, 48.0))
    print(f"Diagonal distance at Z=32mm: measured={d_diag:.2f} mm, true={true_diag:.2f} mm")
    assert abs(d_diag - true_diag) < 0.8

    # 6. Verify CAD-to-Photo overlay against Visual Hull STL + primitives + auto_slices
    assert Path(res["calibrations_json"]).exists()
    ver_res = json.loads(verify_cad_overlay(scan_dir=str(scan_out), stl_path=str(stl_path)))
    print("CAD Overlay IoU:", ver_res["mean_silhouette_iou"], "EdgeErr mm:", ver_res["mean_edge_error_mm"])
    assert ver_res["mean_silhouette_iou"] is not None and ver_res["mean_silhouette_iou"] > 0.85
    assert Path(ver_res["cad_overlay_sheet_png"]).exists()

    print("ALL END-TO-END METROLOGY TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
