---
name: cornerscan
description: >-
  Reverse-engineer physical objects from 3 or 6 smartphone photos taken inside a 3-wall
  CornerScan calibration corner. Generates printable A4 PDF and laser-cut DXF/SVG rigs,
  ortho-rectifies photos to exact 1 px = N mm scale with parallax slicing, exports DXF/SVG
  contours and 3D Visual Hull STL, and feeds exact coordinates to CAD agents (SolidCraft,
  kompasVibe, CadQuery, OpenSCAD).
---

# CornerScan Reverse-Engineering Workflow

Use the `cornerScan` MCP server (`scan_object_views`, `rectify_view_at_plane`, `measure_photo_points`, `generate_calibration_rig`) — or the `corner-scan` CLI fallback — whenever the user provides photos of an object inside a CornerScan calibration corner or wants to fabricate a rig.

---

## 1. Rig Sizes & Coordinate System

Right-handed millimeter coordinate system with `(0, 0, 0)` at the exact inner bottom corner:
- **`XY` (Floor / `top` photo):** `Z = 0`, `u = X`, `v = Y`
- **`XZ` (Back wall / `front` photo):** `Y = 0`, `u = X`, `v = Z`
- **`YZ` (Left/right wall / `side` photo):** `X = 0`, `u = Y`, `v = Z`

Auto-detected `DICT_4X4_250` marker ID tiers:
- **`S120`** (`120×120×120 mm`, IDs `0–89`): PCBs, brackets, keycaps, small parts (prints on 2× A4 sheets, 3 glue tabs).
- **`M200`** (`200×200×200 mm`, IDs `90–179`): enclosures, housings, covers.
- **`L300`** (`300×300×300 mm`, IDs `180–249`): larger parts (auto-tiled A4 PDF or 3/4 mm plywood).

---

## 2. Digitization & Parallax Slicing Workflow

1. **Run `scan_object_views`:**
   - Pass `top_photo`, `front_photo`, `side_photo` (plus optional `bottom_photo`, `back_photo`, `left_photo`, `empty_*_photo`) and `output_dir`.
   - Use `px_per_mm=10.0` (`1 px = 0.100 mm`) for normal objects, or `px_per_mm=20.0` (`1 px = 0.050 mm`) for small objects (`< 50 mm`).
2. **Inspect visuals & JSON:**
   - Read `measurements.json` (`reprojection_rmse_mm`, `backing_plane_3d_bbox_mm`, `estimated_3d_bbox_mm`, `views.*.primitives`, `views.*.holes`, `auto_slices`).
   - Open `blueprint_zoom_sheet.png` (and `blueprint_slices_sheet.png` if generated!) to inspect the uncropped silhouette, step shelves, symmetry, corner radii, and sloped angles.
3. **Eliminate parallax on stepped/elevated planes (`rectify_view_at_plane`):**
   - `offset = 0` (`backing_bbox`) is exact only for features touching `Z=0`, `Y=0`, or `X=0`.
   - `auto_slices` automatically slices detected `Z` steps and `X/Y` mid-planes; call `rectify_view_at_plane` for any additional custom ledge height/depth.
4. **Point-to-point measurements (`measure_photo_points`):**
   - Convert raw camera pixel coordinates `[x, y]` to exact 3D `(X, Y, Z)` mm on any `offset_mm` plane.
5. **Closed-loop CAD verification (`verify_cad_overlay`):**
   - After exporting `.stl` from SolidCraft or KOMPAS-3D, call `verify_cad_overlay(scan_dir, stl_path)` and inspect `cad_overlay_sheet.png` + `mean_silhouette_iou` / `mean_edge_error_mm` to catch and fix any angle, taper, or feature misalignment directly against the real photos!

---

## 3. CAD Reconstruction Handoff

### SolidCraft MCP (`solidcraft`)
- Use `solidcraft` parameters (`W`, `D`, `H_base`, etc.) directly in millimeters.
- Sketch plane axis mapping in SolidCraft:
  - `XY`: `(x, y) -> (X, Y)`, normal `+Z`
  - `XZ`: `(x, y) -> (X, -Z)` (**`-Z` on sketch `+y`!**), normal `+Y`
  - `YZ`: `(x, y) -> (Y, Z)`, normal `+X`
- Prefer `solid.loft` + `solid.fillet` for tapered keycaps/housings and `sketch.rectangle.rounded` for base outlines, then verify with `measure` and `screenshot`.

### KOMPAS-3D (`kompasVibe`)
- Read `kompasvibe/SKILL.md` before calling `kompasVibe` tools.
- `XY` maps `(u, v) -> (X, Y)`; on `XZ` remember KOMPAS sketch `+v` points to `-Z`.
- Use `kompas_measure_mesh` on `visual_hull.stl` if cross-section verification is needed.
