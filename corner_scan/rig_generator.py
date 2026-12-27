"""Generate printable (PDF/SVG) and laser-cuttable (DXF/SVG) 3-wall calibration corner rigs.

Outputs:
1. Laser-cut + engrave DXF (layers: CUT, ENGRAVE_MARKERS, ENGRAVE_TICKS, TEXT)
2. Laser-cut + engrave SVG (color-coded for LightBurn / Corel / LaserGRBL)
3. Printable A4 PDF (1:1 millimeter scale with fold/glue tabs, 50 mm verification bar, and auto-tiling for 300 mm)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import ezdxf
import numpy as np
import svgwrite
from reportlab.lib.pagesizes import A3, A4
from reportlab.lib.units import mm as RL_MM
from reportlab.pdfgen import canvas

from .rig_spec import MarkerSpec, PlaneName, RigSpec, build_rig_spec


def marker_binary_grid(marker_id: int) -> np.ndarray:
    """Return a 6x6 boolean array (True = black/dark cell) for DICT_4X4_250 marker_id.

    Row 0 is top edge (TL->TR), Row 5 is bottom edge (BL->BR).
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    # 6 cells total (1px border + 4px data + 1px border). Generate at 60px and sample centers.
    img = cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), 60, borderBits=1)
    grid = np.zeros((6, 6), dtype=bool)
    for r in range(6):
        for c in range(6):
            grid[r, c] = img[r * 10 + 5, c * 10 + 5] < 128
    return grid


def marker_panel_corners_2d(marker: MarkerSpec, size_mm: float) -> np.ndarray:
    """Return upright, unmirrored (TL, TR, BR, BL) corners in physical 2D panel coordinates (px, py).

    Physical panel (px, py) convention (printed/engraved face up, +px right, +py up):
    - XY (Floor, Z=0):     px = X,     py = Y   (seams at X=0 left, Y=0 bottom)
    - YZ (Right wall, X=0): px = Y,     py = Z   (seams at Y=0 left, Z=0 bottom)
    - XZ (Left wall, Y=0):  px = S - X, py = Z   (seams at X=0 right, Z=0 bottom)
    """
    s = marker.size_mm
    if marker.plane == "XZ":
        px0 = size_mm - (marker.u_min + s)
        px1 = size_mm - marker.u_min
    else:
        px0 = marker.u_min
        px1 = marker.u_min + s
    py0 = marker.v_min
    py1 = marker.v_min + s
    return np.array(
        [
            [px0, py1],
            [px1, py1],
            [px1, py0],
            [px0, py0],
        ],
        dtype=np.float64,
    )


def marker_black_cell_quads_panel(marker: MarkerSpec, size_mm: float) -> List[np.ndarray]:
    """Return list of 4-point quads (shape (4, 2)) in unmirrored physical panel (px, py) for all black cells."""
    grid = marker_binary_grid(marker.marker_id)
    tl, tr, br, bl = marker_panel_corners_2d(marker, size_mm)
    u_vec = (tr - tl) / 6.0
    v_vec = (bl - tl) / 6.0

    quads: List[np.ndarray] = []
    for r in range(6):
        for c in range(6):
            if grid[r, c]:
                p0 = tl + c * u_vec + r * v_vec
                p1 = p0 + u_vec
                p2 = p0 + u_vec + v_vec
                p3 = p0 + v_vec
                quads.append(np.stack([p0, p1, p2, p3], axis=0))
    return quads


def _finger_edge_points(
    length: float,
    thickness: float,
    n_tabs: int,
    start_out: bool,
    axis: str = "x",
    fixed_base: float = 0.0,
    out_sign: float = -1.0,
) -> List[Tuple[float, float]]:
    """Generate a finger-joint polyline along [0, length] protruding by out_sign * thickness."""
    seg = length / n_tabs
    pts: List[Tuple[float, float]] = []
    y_in = fixed_base
    y_out = fixed_base + out_sign * thickness

    cur_out = start_out
    for i in range(n_tabs):
        x0 = i * seg
        x1 = (i + 1) * seg
        y = y_out if cur_out else y_in
        if axis == "x":
            pts.append((x0, y))
            pts.append((x1, y))
        else:
            pts.append((y, x0))
            pts.append((y, x1))
        cur_out = not cur_out
    return pts


def _build_panel_outlines(size_mm: float, thickness_mm: float) -> Dict[str, List[Tuple[float, float]]]:
    """Build closed polygon outlines (in mm) for Floor (XY), Back (XZ), and Left (YZ) panels.

    Inner usable corner is [0, S] x [0, S] on every panel; interlocking tabs occupy [-T, 0]
    so the interior corner [0, S]^3 stays completely flush and unobstructed.
    """
    S = float(size_mm)
    T = float(thickness_mm)
    # Odd number of segments >= 5 gives symmetric tabs on both ends
    n_tabs = max(5, int(round(S / 25.0)) | 1)

    # 1. FLOOR (XY): spans u=X in [-T, S], v=Y in [-T, S]
    # Bottom edge (X in 0..S, Y in -T..0) interlocks with XZ bottom edge.
    # Left edge (Y in 0..S, X in -T..0) interlocks with YZ bottom edge.
    floor_bottom = _finger_edge_points(S, T, n_tabs, start_out=True, axis="x", fixed_base=0.0, out_sign=-1.0)
    floor_left = _finger_edge_points(S, T, n_tabs, start_out=True, axis="y", fixed_base=0.0, out_sign=-1.0)
    floor_poly: List[Tuple[float, float]] = [
        (-T, -T),
        (0.0, -T),
        *floor_bottom,
        (S, S),
        (0.0, S),
        *reversed(floor_left),
        (-T, 0.0),
    ]

    # 2. BACK WALL (XZ): inner face at Y=0, panel (px = S - X, py = Z) in [0, S] x [0, S]
    # Bottom edge (px in 0..S, py in -T..0) is INVERSE of floor_bottom.
    # Right edge (py in 0..S, px in S..S+T) is X=0 seam, interlocking with YZ's left edge (Y=0).
    xz_bottom = _finger_edge_points(S, T, n_tabs, start_out=False, axis="x", fixed_base=0.0, out_sign=-1.0)
    xz_right = _finger_edge_points(S, T, n_tabs, start_out=True, axis="y", fixed_base=S, out_sign=1.0)
    xz_poly: List[Tuple[float, float]] = [
        (0.0, 0.0),
        *xz_bottom,
        *xz_right,
        (0.0, S),
    ]

    # 3. LEFT WALL (YZ): inner face at X=0, local (u=Y, v=Z) in [0, S] x [0, S]
    # Bottom edge (Y in 0..S, Z in -T..0) is INVERSE of floor_left.
    # Left/back edge (Z in 0..S, Y in -T..0) is INVERSE of xz_left.
    yz_bottom = _finger_edge_points(S, T, n_tabs, start_out=False, axis="x", fixed_base=0.0, out_sign=-1.0)
    yz_left = _finger_edge_points(S, T, n_tabs, start_out=False, axis="y", fixed_base=0.0, out_sign=-1.0)
    yz_poly: List[Tuple[float, float]] = [
        (0.0, 0.0),
        *yz_bottom,
        (S, S),
        (0.0, S),
        *reversed(yz_left),
    ]

    # 4. Two external 90-deg corner reinforcement gussets (right triangles)
    gusset_len = min(70.0, max(40.0, round(S * 0.35)))
    gusset_poly: List[Tuple[float, float]] = [
        (0.0, 0.0),
        (gusset_len, 0.0),
        (0.0, gusset_len),
    ]

    return {
        "XY": _dedup_poly(floor_poly),
        "XZ": _dedup_poly(xz_poly),
        "YZ": _dedup_poly(yz_poly),
        "GUSSET": gusset_poly,
    }


def _dedup_poly(pts: List[Tuple[float, float]], eps: float = 1e-6) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > eps:
            out.append((round(p[0], 4), round(p[1], 4)))
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def _ruler_ticks_panel(plane: PlaneName, size_mm: float, workzone_mm: float) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Generate clean millimeter ticks along the inner 0-seams in physical panel (px, py) coords."""
    lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    max_tick = int(math.floor(size_mm))
    wz = float(workzone_mm)
    if plane == "XZ":
        # Inner corner (0,0,0) is at bottom-right (px=S, py=0); ticks run along py=0 (leftward) and px=S (upward)
        for mm in range(0, max_tick + 1, 5):
            tick_len = 3.5 if mm % 10 == 0 else 2.0
            lines.append(((size_mm - float(mm), 0.0), (size_mm - float(mm), tick_len)))
            lines.append(((size_mm, float(mm)), (size_mm - tick_len, float(mm))))
        lines.append(((size_mm - wz, 0.0), (size_mm - wz, wz)))
        lines.append(((size_mm - wz, wz), (size_mm, wz)))
    else:
        # Inner corner (0,0,0) is at bottom-left (px=0, py=0)
        for mm in range(0, max_tick + 1, 5):
            tick_len = 3.5 if mm % 10 == 0 else 2.0
            lines.append(((float(mm), 0.0), (float(mm), tick_len)))
            lines.append(((0.0, float(mm)), (tick_len, float(mm))))
        lines.append(((wz, 0.0), (wz, wz)))
        lines.append(((0.0, wz), (wz, wz)))
    return lines


def generate_laser_dxf(
    spec: RigSpec,
    out_path: str | Path,
    thickness_mm: float = 3.0,
) -> Path:
    """Export a ready-to-cut/engrave R2010 DXF file in exact millimeters."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()

    doc.layers.add("CUT", color=1)             # Red: laser cut
    doc.layers.add("ENGRAVE_MARKERS", color=7) # Black/White: raster/fill engrave ArUco cells
    doc.layers.add("ENGRAVE_TICKS", color=5)   # Blue: light vector score ticks & labels

    S = spec.size_mm
    T = float(thickness_mm)
    gap = 20.0
    panels = _build_panel_outlines(S, T)

    # Arrange 3 panels side-by-side in modelspace
    offsets: Dict[PlaneName, Tuple[float, float]] = {
        "XY": (T, T),
        "XZ": (T + S + gap + T, T),
        "YZ": (T + (S + gap + T) * 2 + T, T),
    }

    for plane in ("XY", "XZ", "YZ"):
        ox, oy = offsets[plane]
        poly = [(x + ox, y + oy) for (x, y) in panels[plane]]
        msp.add_lwpolyline(poly, close=True, dxfattribs={"layer": "CUT"})

        # Ruler ticks & workzone guide
        for p0, p1 in _ruler_ticks_panel(plane, S, spec.clean_workzone_mm):
            msp.add_line((p0[0] + ox, p0[1] + oy), (p1[0] + ox, p1[1] + oy), dxfattribs={"layer": "ENGRAVE_TICKS"})

        # ArUco markers
        for marker in spec.markers_for_plane(plane):
            for quad in marker_black_cell_quads_panel(marker, S):
                pts = [(float(p[0] + ox), float(p[1] + oy)) for p in quad]
                msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "ENGRAVE_MARKERS"})
                hatch = msp.add_hatch(dxfattribs={"layer": "ENGRAVE_MARKERS"})
                hatch.paths.add_polyline_path(pts, is_closed=True)

        label = f"CORNER-SCAN {spec.tier_name} | {plane} | T={T:.1f}mm"
        lbl_x = ox + (S - 72.0 if plane == "XZ" else 6.0)
        msp.add_text(
            label,
            height=3.5,
            dxfattribs={"layer": "ENGRAVE_TICKS", "insert": (lbl_x, oy + 6.0)},
        )

    # Add 2 gussets to the right
    gx0 = T + (S + gap + T) * 3 + T
    for idx in range(2):
        gy = T + idx * (75.0 + 10.0)
        gpoly = [(x + gx0, y + gy) for (x, y) in panels["GUSSET"]]
        msp.add_lwpolyline(gpoly, close=True, dxfattribs={"layer": "CUT"})

    doc.saveas(str(out_path))
    return out_path


def generate_laser_svg(
    spec: RigSpec,
    out_path: str | Path,
    thickness_mm: float = 3.0,
) -> Path:
    """Export an exact 1:1 mm SVG for laser cutting (red stroke) and engraving (black fill, blue score)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    S = spec.size_mm
    T = float(thickness_mm)
    gap = 20.0
    gusset_len = min(70.0, max(40.0, round(S * 0.35)))
    total_w = T + (S + gap + T) * 3 + T + gusset_len + 20.0
    total_h = max(S + 2 * T + 20.0, gusset_len * 2 + 30.0)

    dwg = svgwrite.Drawing(
        str(out_path),
        size=(f"{total_w:.2f}mm", f"{total_h:.2f}mm"),
        viewBox=f"0 0 {total_w:.4f} {total_h:.4f}",
    )
    g_cut = dwg.add(dwg.g(id="CUT", fill="none", stroke="#FF0000", stroke_width="0.2"))
    g_engrave = dwg.add(dwg.g(id="ENGRAVE_MARKERS", fill="#000000", stroke="none"))
    g_ticks = dwg.add(dwg.g(id="ENGRAVE_TICKS", fill="none", stroke="#0000FF", stroke_width="0.15"))

    panels = _build_panel_outlines(S, T)
    offsets: Dict[PlaneName, Tuple[float, float]] = {
        "XY": (T + 5.0, T + 5.0),
        "XZ": (T + 5.0 + S + gap + T, T + 5.0),
        "YZ": (T + 5.0 + (S + gap + T) * 2 + T, T + 5.0),
    }

    def to_svg_y(y_mm: float) -> float:
        return total_h - y_mm

    for plane in ("XY", "XZ", "YZ"):
        ox, oy = offsets[plane]
        poly = [(x + ox, to_svg_y(y + oy)) for (x, y) in panels[plane]]
        g_cut.add(dwg.polygon(poly))

        for p0, p1 in _ruler_ticks_panel(plane, S, spec.clean_workzone_mm):
            g_ticks.add(
                dwg.line(
                    (p0[0] + ox, to_svg_y(p0[1] + oy)),
                    (p1[0] + ox, to_svg_y(p1[1] + oy)),
                )
            )

        for marker in spec.markers_for_plane(plane):
            for quad in marker_black_cell_quads_panel(marker, S):
                pts = [(float(p[0] + ox), to_svg_y(float(p[1] + oy))) for p in quad]
                g_engrave.add(dwg.polygon(pts))

        lbl_x = ox + (S - 45.0 if plane == "XZ" else 6.0)
        g_ticks.add(
            dwg.text(
                f"{spec.tier_name} {plane} T={T:.1f}mm",
                insert=(lbl_x, to_svg_y(oy + 6.0)),
                font_size="3.5",
                fill="#0000FF",
                stroke="none",
            )
        )

    gx0 = T + 5.0 + (S + gap + T) * 3 + T
    for idx in range(2):
        gy = T + 5.0 + idx * (gusset_len + 10.0)
        gpoly = [(x + gx0, to_svg_y(y + gy)) for (x, y) in panels["GUSSET"]]
        g_cut.add(dwg.polygon(gpoly))

    dwg.save()
    return out_path


def _draw_beveled_tab(
    c: canvas.Canvas,
    x_mm: float,
    y_mm: float,
    length_mm: float,
    tab_w_mm: float,
    side: str,
    label: str = "",
) -> None:
    """Draw a 45-deg beveled glue tab along 'left', 'right', or 'bottom' of a square panel."""
    c.saveState()
    c.setStrokeColorRGB(0.25, 0.25, 0.25)
    c.setLineWidth(0.5)
    bevel = min(tab_w_mm, 10.0)
    p = c.beginPath()
    if side == "left":
        p.moveTo(x_mm * RL_MM, y_mm * RL_MM)
        p.lineTo((x_mm - tab_w_mm) * RL_MM, (y_mm + bevel) * RL_MM)
        p.lineTo((x_mm - tab_w_mm) * RL_MM, (y_mm + length_mm - bevel) * RL_MM)
        p.lineTo(x_mm * RL_MM, (y_mm + length_mm) * RL_MM)
    elif side == "right":
        p.moveTo((x_mm + length_mm) * RL_MM, y_mm * RL_MM)
        p.lineTo((x_mm + length_mm + tab_w_mm) * RL_MM, (y_mm + bevel) * RL_MM)
        p.lineTo((x_mm + length_mm + tab_w_mm) * RL_MM, (y_mm + length_mm - bevel) * RL_MM)
        p.lineTo((x_mm + length_mm) * RL_MM, (y_mm + length_mm) * RL_MM)
    elif side == "bottom":
        p.moveTo(x_mm * RL_MM, y_mm * RL_MM)
        p.lineTo((x_mm + bevel) * RL_MM, (y_mm - tab_w_mm) * RL_MM)
        p.lineTo((x_mm + length_mm - bevel) * RL_MM, (y_mm - tab_w_mm) * RL_MM)
        p.lineTo((x_mm + length_mm) * RL_MM, y_mm * RL_MM)
    c.drawPath(p, stroke=1, fill=0)

    if label:
        c.setFillColorRGB(0.35, 0.35, 0.35)
        c.setFont("Helvetica", 5.5)
        if side == "bottom":
            c.drawCentredString((x_mm + length_mm / 2.0) * RL_MM, (y_mm - tab_w_mm * 0.65) * RL_MM, label)
        elif side == "left":
            c.translate((x_mm - tab_w_mm * 0.45) * RL_MM, (y_mm + length_mm / 2.0) * RL_MM)
            c.rotate(90)
            c.drawCentredString(0, 0, label)
        elif side == "right":
            c.translate((x_mm + length_mm + tab_w_mm * 0.55) * RL_MM, (y_mm + length_mm / 2.0) * RL_MM)
            c.rotate(90)
            c.drawCentredString(0, 0, label)
    c.restoreState()


def _draw_plane_on_pdf(
    c: canvas.Canvas,
    spec: RigSpec,
    plane: PlaneName,
    origin_x_mm: float,
    origin_y_mm: float,
    clip_rect_mm: Tuple[float, float, float, float] | None = None,
    glue_edges: Tuple[Tuple[str, str], ...] = (),
) -> None:
    """Draw one S x S face onto a ReportLab PDF canvas in 1:1 mm coordinates.

    origin_x_mm, origin_y_mm is the bottom-left corner of the S x S panel on the page.
    glue_edges: tuple of (side, label) e.g. (('left', 'GLUE TO YZ'), ('bottom', 'GLUE TO XZ')).
    """
    S = spec.size_mm
    c.saveState()
    if clip_rect_mm is not None:
        cx, cy, cw, ch = clip_rect_mm
        p = c.beginPath()
        p.rect(cx * RL_MM, cy * RL_MM, cw * RL_MM, ch * RL_MM)
        c.clipPath(p, stroke=0, fill=0)

    # Outer square boundary (cut/fold border): solid where cut, dashed along glue fold seams
    glue_sides = {side for side, _ in glue_edges}
    c.setStrokeColorRGB(0.15, 0.15, 0.15)
    c.setLineWidth(0.6)
    edges_coords = {
        "bottom": ((origin_x_mm, origin_y_mm), (origin_x_mm + S, origin_y_mm)),
        "top": ((origin_x_mm, origin_y_mm + S), (origin_x_mm + S, origin_y_mm + S)),
        "left": ((origin_x_mm, origin_y_mm), (origin_x_mm, origin_y_mm + S)),
        "right": ((origin_x_mm + S, origin_y_mm), (origin_x_mm + S, origin_y_mm + S)),
    }
    for side_name, (p0, p1) in edges_coords.items():
        if side_name in glue_sides:
            c.setDash(3, 3)
        else:
            c.setDash()
        c.line(p0[0] * RL_MM, p0[1] * RL_MM, p1[0] * RL_MM, p1[1] * RL_MM)
    c.setDash()

    for side, lbl in glue_edges:
        _draw_beveled_tab(c, origin_x_mm, origin_y_mm, S, 12.0, side, lbl)

    # Ruler ticks (inner 0-seams + workzone outline)
    c.setStrokeColorRGB(0.55, 0.55, 0.55)
    c.setLineWidth(0.35)
    for p0, p1 in _ruler_ticks_panel(plane, S, spec.clean_workzone_mm):
        c.line(
            (origin_x_mm + p0[0]) * RL_MM,
            (origin_y_mm + p0[1]) * RL_MM,
            (origin_x_mm + p1[0]) * RL_MM,
            (origin_y_mm + p1[1]) * RL_MM,
        )

    # Millimeter labels every 20 mm along inner seams
    c.setFillColorRGB(0.45, 0.45, 0.45)
    c.setFont("Helvetica", 5.5)
    for mm_val in range(20, int(S), 20):
        if plane == "XZ":
            c.drawString((origin_x_mm + S - mm_val - 2.0) * RL_MM, (origin_y_mm + 4.5) * RL_MM, str(mm_val))
            c.drawString((origin_x_mm + S - 9.5) * RL_MM, (origin_y_mm + mm_val - 1.5) * RL_MM, str(mm_val))
        else:
            c.drawString((origin_x_mm + mm_val - 2.0) * RL_MM, (origin_y_mm + 4.5) * RL_MM, str(mm_val))
            c.drawString((origin_x_mm + 4.5) * RL_MM, (origin_y_mm + mm_val - 1.5) * RL_MM, str(mm_val))

    # Crisp vector ArUco cells (unmirrored on all 3 planes)
    c.setFillColorRGB(0, 0, 0)
    for marker in spec.markers_for_plane(plane):
        for quad in marker_black_cell_quads_panel(marker, S):
            path = c.beginPath()
            path.moveTo((origin_x_mm + quad[0, 0]) * RL_MM, (origin_y_mm + quad[0, 1]) * RL_MM)
            for k in (1, 2, 3):
                path.lineTo((origin_x_mm + quad[k, 0]) * RL_MM, (origin_y_mm + quad[k, 1]) * RL_MM)
            path.close()
            c.drawPath(path, stroke=0, fill=1)

    # Plane title inside clean corner label
    c.setFillColorRGB(0.25, 0.25, 0.25)
    c.setFont("Helvetica-Bold", 7)
    if plane == "XZ":
        c.drawRightString((origin_x_mm + S - 8.0) * RL_MM, (origin_y_mm + 9.5) * RL_MM, f"<- (0,0,0) | BACK WALL (XZ, Y=0) | {spec.tier_name}")
    elif plane == "YZ":
        c.drawString((origin_x_mm + 8.0) * RL_MM, (origin_y_mm + 9.5) * RL_MM, f"(0,0,0) -> | RIGHT WALL (YZ, X=0) | {spec.tier_name}")
    else:
        c.drawString((origin_x_mm + 8.0) * RL_MM, (origin_y_mm + 9.5) * RL_MM, f"(0,0,0) -> | FLOOR (XY, Z=0) | {spec.tier_name}")
    c.restoreState()


def _draw_scale_check_bar(c: canvas.Canvas, x_mm: float, y_mm: float, title: str) -> None:
    """Draw a 50 mm verification ruler and print instruction on PDF."""
    c.saveState()
    c.setFont("Helvetica-Bold", 8)
    c.setFillColorRGB(0.1, 0.1, 0.1)
    c.drawString(x_mm * RL_MM, (y_mm + 7.0) * RL_MM, title)
    c.setFont("Helvetica", 7)
    c.drawString(
        x_mm * RL_MM,
        (y_mm + 3.5) * RL_MM,
        "PRINT AT 100% / ACTUAL SIZE (DO NOT FIT TO PAGE). Verify 50.0 mm bar below with ruler:",
    )
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.8)
    c.line(x_mm * RL_MM, y_mm * RL_MM, (x_mm + 50.0) * RL_MM, y_mm * RL_MM)
    for d in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0):
        c.line((x_mm + d) * RL_MM, (y_mm - 1.5) * RL_MM, (x_mm + d) * RL_MM, (y_mm + 1.5) * RL_MM)
    c.drawString((x_mm + 52.0) * RL_MM, (y_mm - 1.0) * RL_MM, "50.0 mm")
    c.restoreState()


def generate_printable_pdf(
    spec: RigSpec,
    out_path: str | Path,
    paper: str = "A4",
) -> Path:
    """Generate a 1:1 scale printable PDF (automatically multi-page / tiled on A4 for 200/300 mm)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pagesize = A3 if paper.upper() == "A3" else A4
    page_w_mm = pagesize[0] / RL_MM
    page_h_mm = pagesize[1] / RL_MM
    S = spec.size_mm

    c = canvas.Canvas(str(out_path), pagesize=pagesize)
    c.setTitle(f"CornerScan Rig {spec.tier_name} ({int(S)}mm)")

    if S <= 130.0 and paper.upper() == "A4":
        # Fits cleanly with ZERO overlap and EXACTLY 3 beveled glue tabs for the 3 seams:
        # Sheet 1: XY (tabs: left->YZ bottom, bottom->XZ bottom) + YZ (tab: left->XZ right)
        # Sheet 2: XZ (0 tabs, mates cleanly onto the 3 tabs from Sheet 1)
        ox = (page_w_mm - S) / 2.0 + 4.0
        _draw_scale_check_bar(c, 15.0, page_h_mm - 15.0, f"CornerScan {spec.tier_name} ({int(S)}x{int(S)}x{int(S)} mm) - Sheet 1/2")
        _draw_plane_on_pdf(
            c,
            spec,
            "XY",
            ox,
            150.0,
            glue_edges=(("left", "GLUE UNDER YZ BOTTOM"), ("bottom", "GLUE UNDER XZ BOTTOM")),
        )
        _draw_plane_on_pdf(
            c,
            spec,
            "YZ",
            ox,
            10.0,
            glue_edges=(("left", "GLUE BEHIND XZ RIGHT"),),
        )
        c.showPage()

        _draw_scale_check_bar(c, 15.0, page_h_mm - 15.0, f"CornerScan {spec.tier_name} ({int(S)}x{int(S)}x{int(S)} mm) - Sheet 2/2")
        _draw_plane_on_pdf(c, spec, "XZ", ox, 125.0, glue_edges=())
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(15 * RL_MM, 92 * RL_MM, "Assembly (3 seams, 3 tabs - fold tabs BACK/OUTWARD 90 deg):")
        c.setFont("Helvetica", 8)
        c.drawString(15 * RL_MM, 84 * RL_MM, "1. Cut along solid outer lines; fold along dashed tab lines toward the BACK.")
        c.drawString(15 * RL_MM, 77 * RL_MM, "2. Glue YZ bottom onto XY left tab, and XZ bottom onto XY bottom tab (90 deg).")
        c.drawString(15 * RL_MM, 70 * RL_MM, "3. Glue YZ left tab behind XZ right edge. All three (0,0,0) corners meet at the inner corner.")
        c.drawString(15 * RL_MM, 63 * RL_MM, "Tip: Back the outer faces with cardboard/foamboard for rigid 90 deg walls.")
        c.showPage()
    elif S <= page_w_mm - 8.0 and S <= page_h_mm - 32.0:
        # 200mm on A4 (210x297) or 300mm on A3: 1 face per page, 2 bottom tabs + 1 corner joiner strip
        ox = (page_w_mm - S) / 2.0
        _draw_scale_check_bar(c, 10.0, page_h_mm - 15.0, f"CornerScan {spec.tier_name} - XY FLOOR (1/3)")
        _draw_plane_on_pdf(c, spec, "XY", ox, 52.0, glue_edges=())
        # Separate 90-deg corner joiner strip for the vertical XZ-YZ seam (so width stays <= 200mm on A4)
        strip_y = 14.0
        c.setStrokeColorRGB(0.15, 0.15, 0.15)
        c.setLineWidth(0.6)
        c.rect(ox * RL_MM, strip_y * RL_MM, S * RL_MM, 24.0 * RL_MM, stroke=1, fill=0)
        c.setDash(3, 3)
        c.line(ox * RL_MM, (strip_y + 12.0) * RL_MM, (ox + S) * RL_MM, (strip_y + 12.0) * RL_MM)
        c.setDash()
        c.setFont("Helvetica", 6.5)
        c.drawCentredString((ox + S / 2.0) * RL_MM, (strip_y + 16.0) * RL_MM, "VERTICAL SEAM JOINER STRIP (fold 90 deg, glue behind XZ-YZ corner)")
        c.showPage()

        for idx, (plane, lbl) in enumerate((("XZ", "GLUE BEHIND XY BOTTOM"), ("YZ", "GLUE BEHIND XY LEFT")), start=2):
            _draw_scale_check_bar(c, 10.0, page_h_mm - 15.0, f"CornerScan {spec.tier_name} - {plane} ({idx}/3)")
            _draw_plane_on_pdf(c, spec, plane, ox, 24.0, glue_edges=(("bottom", lbl),))
            c.showPage()
    else:
        # Automatic 2x2 A4 tiling with registration crosses for 300mm (or larger)
        usable_w = page_w_mm - 24.0  # ~186 mm
        usable_h = page_h_mm - 40.0  # ~257 mm
        nx = max(1, math.ceil(S / usable_w))
        ny = max(1, math.ceil(S / usable_h))
        tile_w = S / nx
        tile_h = S / ny
        margin_x = (page_w_mm - tile_w) / 2.0
        margin_y = 20.0

        for plane in ("XY", "XZ", "YZ"):
            for iy in range(ny):
                for ix in range(nx):
                    tx0 = ix * tile_w
                    ty0 = iy * tile_h
                    _draw_scale_check_bar(
                        c,
                        12.0,
                        page_h_mm - 15.0,
                        f"CornerScan {spec.tier_name} | {plane} | Tile ({ix + 1}/{nx}, {iy + 1}/{ny})",
                    )
                    clip = (margin_x - 1.0, margin_y - 1.0, tile_w + 2.0, tile_h + 2.0)
                    _draw_plane_on_pdf(
                        c,
                        spec,
                        plane,
                        origin_x_mm=margin_x - tx0,
                        origin_y_mm=margin_y - ty0,
                        clip_rect_mm=clip,
                        glue_edges=(),
                    )
                    # Alignment crosshairs at tile corners
                    c.setStrokeColorRGB(0.8, 0.0, 0.0)
                    c.setLineWidth(0.5)
                    for cx_m in (margin_x, margin_x + tile_w):
                        for cy_m in (margin_y, margin_y + tile_h):
                            c.line((cx_m - 3) * RL_MM, cy_m * RL_MM, (cx_m + 3) * RL_MM, cy_m * RL_MM)
                            c.line(cx_m * RL_MM, (cy_m - 3) * RL_MM, cx_m * RL_MM, (cy_m + 3) * RL_MM)
                    c.showPage()

    c.save()
    return out_path


def generate_all_rigs(
    output_dir: str | Path,
    sizes_mm: List[float] | None = None,
    thicknesses_mm: List[float] | None = None,
) -> Dict[str, List[str]]:
    """Generate DXF, SVG, and printable PDFs for the requested sizes and thicknesses."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sizes = sizes_mm or [120.0, 200.0, 300.0]
    thicknesses = thicknesses_mm or [3.0, 4.0]

    generated: Dict[str, List[str]] = {"dxf": [], "svg": [], "pdf": []}
    for size in sizes:
        spec = build_rig_spec(size)
        tier_dir = out_root / spec.tier_name
        tier_dir.mkdir(parents=True, exist_ok=True)

        pdf_a4 = generate_printable_pdf(spec, tier_dir / f"rig_{spec.tier_name}_print_A4.pdf", paper="A4")
        generated["pdf"].append(str(pdf_a4))

        for t in thicknesses:
            t_tag = f"{t:g}mm".replace(".", "_")
            dxf_p = generate_laser_dxf(spec, tier_dir / f"rig_{spec.tier_name}_laser_{t_tag}.dxf", thickness_mm=t)
            svg_p = generate_laser_svg(spec, tier_dir / f"rig_{spec.tier_name}_laser_{t_tag}.svg", thickness_mm=t)
            generated["dxf"].append(str(dxf_p))
            generated["svg"].append(str(svg_p))

    return generated
