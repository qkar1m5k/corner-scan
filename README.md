# CornerScan

> [Русская версия (README.ru.md)](README.ru.md)

**3-Wall Calibration Corner Reverse-Engineering Toolkit — CLI, Local Web GUI, MCP Server & AI Agent Skill**

CornerScan turns **3 smartphone photos** (or 6 for flipped undersides) taken inside a printable or laser-cut 3-wall calibration corner into metric **ortho-rectified blueprints (`1 px = N mm`)**, **1:1 mm DXF/SVG vector contours**, **parallax-corrected planar slices**, and a **perspective-carved 3D Visual Hull STL** — ready for human CAD work or autonomous AI CAD modeling (SolidCraft, KOMPAS-3D, CadQuery, OpenSCAD).

---

## Why CornerScan?

Manual reverse-engineering with calipers is slow and error-prone on curves, chamfers, and hole patterns, while standard smartphone photogrammetry lacks reliable metric scale and struggles with smooth/glossy surfaces.

CornerScan solves scale, distortion, and coordinate alignment in hardware + math:
1. **Rigid 3-Plane Reference `(0, 0, 0)`**: Three mutually perpendicular planes (`XY` floor, `XZ` back wall, `YZ` side wall) carry `DICT_4X4_250` ArUco markers in disjoint ID ranges (`S120`, `M200`, `L300`).
2. **Multi-View Bundle Adjustment**: Jointly optimizes shared smartphone intrinsics `(f, k1)` and per-view 3D poses across all photos simultaneously — even when one view sees fewer side-wall markers.
3. **Sub-Pixel Contours & CAD Primitive Fitting**: Refines silhouettes along image gradient normals and automatically extracts corner fillet radii, symmetry IoU, sloped segment angles, and `Z` step shelves.
4. **Auto Multi-Slice & Zero-Parallax Slicing**: Automatically detects height/depth steps (`Z = 16.2 mm`, mid-planes) and re-projects camera rays onto any `offset_mm` slice plane.
5. **CAD-to-Photo Overlay Verification Loop (`verify-cad`)**: Projects any exported CAD `.stl` back onto all 3 original smartphone photos to measure exact 2D Silhouette IoU & millimeter edge error.
6. **AI-Native CAD Handoff**: Exposes an **MCP server (`cornerScan`)** and **AI Skill (`cornerscan`)** for SolidCraft, KOMPAS-3D (`kompasVibe`), CadQuery, and OpenSCAD.

---

## Real-World Case Study (3D-Printed Keycap on Paper S120 Rig)

We printed the `S120` (`120×120×120 mm`) paper corner on A4, placed a pink 3D-printed novelty keycap (`22.6 × 22.8 × 24.3 mm`) flush into `(0, 0, 0)`, and captured 3 handheld phone photos.

### 1. Ortho-Rectified Views (`1 px = 0.050 mm`, `20 px/mm`)
![Uncropped Ortho Blueprint Zoom](docs/images/demo_keycap_ortho_zoom.png)

* **Auto-detected rig:** `S120` (`14–16` markers per view across all 3 planes, `self_calibrated = true`)
* **Calibration reprojection RMSE:** `top = 0.249 mm`, `front = 0.506 mm`, `side = 0.412 mm` (handheld paper rig without backing board)

### 2. Parallax-Compensated Planar Slices (`Z = 15.0 mm`, `Y = 11.3 mm`, `X = 11.3 mm`)
![Parallax-Compensated Slices](docs/images/demo_keycap_slices.png)

Slicing directly at the keycap rim (`Z = 15 mm`) and mid-planes (`Y = 11.3 mm`, `X = 11.3 mm`) eliminates perspective foreshortening and reveals exact coordinates of the pocket walls, dome taper angles, ears, and rear tail directly on the `10 mm` grid.

### 3. Parametric CAD Reconstruction & Closed-Loop Photo Overlay (SolidCraft MCP)
![SolidCraft CAD Reconstruction](docs/images/demo_solidcraft_cad.png)

Using the sliced millimeter coordinates, an AI agent built the parametric `24.2 × 24.4 × 25.85 mm` CAD model (`keycap_solidcraft.sc` / `.step` / `.stl`) directly inside SolidCraft via MCP, then projected it back onto the real photos with `corner-scan verify-cad`:

![CAD-to-Photo Overlay Verification](docs/images/demo_cad_overlay.png)

* **CAD-to-Photo match (on folded A4 paper rig):** `TOP IoU = 90.7% (0.65 mm)`, `SIDE IoU = 90.0% (0.63 mm)`, `FRONT IoU = 82.4% (1.22 mm)`.

---

## Rig Fabrication: Paper (A4 PDF) & Plywood (Laser DXF/SVG)

![S120 Laser-Cut Plywood Layout](docs/images/rig_laser_preview.png)

Pre-generated rigs live in [`rigs/`](rigs/):
* **`S120`** (`120×120×120 mm`, IDs `0–89`): PCBs, keycaps, brackets — prints on **2× A4 sheets** with **3 beveled glue tabs** (one per seam, zero overlap) + `50 mm` ruler check bar.
* **`M200`** (`200×200×200 mm`, IDs `90–179`): housings, enclosures — prints on A4 or laser-cut plywood.
* **`L300`** (`300×300×300 mm`, IDs `180–249`): larger parts — auto-tiled A4 PDF with alignment crosshairs or laser-cut plywood.

Laser DXF/SVG layers:
* `CUT` (red): outer profiles, finger joints (`[-T, 0]` outside the inner corner so `[0, S]³` stays flush), and 2× 90° reinforcement gussets.
* `ENGRAVE_MARKERS` (black fill/hatch): crisp vector ArUco squares.
* `ENGRAVE_TICKS` (blue): millimeter ruler ticks & `(0,0,0)` labels.

---

## Architecture

```
  [3 or 6 Smartphone Photos] ──▶ ArUco DICT_4X4_250 Detector (Standard + CLAHE)
                                          │
                                          ▼
                             3D PnP + Focal/k1 Self-Calibration
                                          │
              ┌───────────────────────────┼───────────────────────────┐
              ▼                           ▼                           ▼
     Ortho Rectification         3D Perspective Visual Hull     Parallax Plane Slicer
   (1 px = N mm + 15mm margin)     (watertight binary STL)     (arbitrary offset_mm)
              │                                                       │
              ▼                                                       ▼
   Lab + GrabCut Segmentation ──▶ DXF / SVG / JSON / Annotated PNGs ──▶ AI Agent / CAD
```

---

## Installation

```bash
git clone https://github.com/qkar1m5k/corner-scan.git
cd corner-scan
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## Usage: 4 Ways to Run

### 1. Local Web GUI (Standalone App)
```bash
corner-scan gui
```
Opens `http://127.0.0.1:8765` in your browser:
* Upload `Top`, `Front`, `Side` (and optional `Empty_*` reference photos)
* Adjust scale (`5`, `10`, `20 px/mm`), inspect Zoom/Full blueprints
* Drag the **Parallax Slice** slider (`0..S mm`) to inspect any cross-section height/depth live
* Download `DXF`, `SVG`, `visual_hull.stl`, `measurements.json`, or generate custom rigs

### 2. Command-Line Interface (CLI)
```bash
# Generate rigs for custom sizes & plywood thicknesses
corner-scan generate-rigs --out rigs --sizes 120 200 300 --thicknesses 3 4

# Full 3-view (or 6-view) digitization at 10 px/mm (1 px = 0.1 mm)
corner-scan scan --top top.jpg --front front.jpg --side side.jpg --out scan_out --px-per-mm 10

# Re-project one photo onto an elevated plane (e.g., Z = 15.0 mm) to eliminate parallax
corner-scan slice --photo top.jpg --plane XY --offset 15.0 --out slice_out

# Verify an exported CAD .stl model directly against the original scan photos
corner-scan verify-cad --scan-dir scan_out --stl part.stl
```

### 3. MCP Server (`cornerScan`)
Register in one command for **Antigravity**, **Claude Desktop**, **Claude Code**, or **Cursor**:
```bash
corner-scan install-mcp --client antigravity   # or claude-desktop, claude-code, cursor, print
```
Exposed MCP tools:
* `generate_calibration_rig` — generate printable PDF + laser DXF/SVG
* `scan_object_views` — full 3/6-view Bundle Adjustment, ortho-rectification, auto-slices, CAD primitives, DXF/SVG/STL/JSON
* `rectify_view_at_plane` — re-project any view onto a parallel plane at `offset_mm`
* `measure_photo_points` — convert raw pixel `[x, y]` coordinates into 3D `(X, Y, Z)` mm
* `verify_cad_overlay` — project an exported `.stl` onto all scan photos & measure IoU / edge error

### 4. AI Agent Skill (`cornerscan`)
Install the portable skill [`skills/cornerscan/SKILL.md`](skills/cornerscan/SKILL.md):
```bash
corner-scan install-skill --target antigravity  # or claude, cursor, codex, /custom/path
```

---

## Honest Engineering Analysis: Strengths & Current Limitations

### What works very well today
* **Metric calibration without calipers:** `0.14–0.25 mm` RMSE on rigid/synthetic targets and `0.25–0.51 mm` on handheld folded paper.
* **Parallax slicing (`rectify_view_at_plane`):** gives sub-millimeter readability of elevated pockets, holes, and slopes when sliced at their true `Z/Y/X` plane.
* **Zero-overlap paper + flush-interior plywood rigs:** `3` beveled glue tabs for `3` seams; laser finger joints sit outside `[0, S]³`.

### Known limitations & roadmap for v0.2
1. **Paper wall flex:** soft A4 paper bends slightly away from 90°, adding `~0.5–1.0 mm` error on vertical walls. *Mitigation:* glue sheets onto foamboard/cardboard or laser-cut 3–4 mm plywood with the included 90° gussets.
2. **Low-contrast / white parts on white paper:** single-shot Lab+GrabCut segmentation needs contrast against the background. *Mitigation:* pass `empty_top_photo` / `empty_front_photo` / `empty_side_photo` for clean background subtraction, or add a removable matte dark-blue/green insert mat.
3. **3-view Visual Hull blind spots:** 3 orthogonal silhouettes cannot carve concave pockets (such as the keycap's top recess) and slightly over-estimate front-top corners due to perspective cone intersection. *Roadmap:* multi-height silhouette fusion + optional 6-view ICP alignment.
4. **Circle detector vs rounded squares:** `HoughCircles` works cleanly on drilled holes, though textured/rounded pockets can still require visual inspection on the ortho grid.

---

## License

[MIT](LICENSE)
