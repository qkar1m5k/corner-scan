"""Standalone local Web UI for CornerScan (zero external web framework dependencies)."""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from .cv_pipeline import load_image_and_exif, rectify_plane, solve_camera_pose
from .geometry import extract_view_features, render_annotated_ortho, segment_object
from .rig_generator import generate_laser_dxf, generate_laser_svg, generate_printable_pdf
from .rig_spec import PlaneName, build_rig_spec
from .scanner import scan_object
from .verify_cad import verify_cad_against_scan

_STATE_LOCK = threading.Lock()
_LAST_SCAN: Dict[str, Any] = {}
_WORK_ROOT = Path(tempfile.gettempdir()) / "corner_scan_ui"

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CornerScan — 3-Wall Metrology & CAD Digitizer</title>
<style>
  :root {
    --bg: #0f141c; --panel: #18202c; --border: #2a3547; --text: #e8eef7;
    --muted: #8ea0b8; --accent: #3b82f6; --accent2: #10b981; --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 14px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #131923; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  header span { color: var(--muted); font-size: 13px; }
  .tabs { display: flex; gap: 8px; }
  .tab { padding: 8px 14px; border-radius: 8px; border: 1px solid var(--border); background: transparent; color: var(--muted); cursor: pointer; font-weight: 600; }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  main { max-width: 1320px; margin: 20px auto; padding: 0 20px; display: grid; grid-template-columns: 360px 1fr; gap: 20px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  h2 { margin: 0 0 12px; font-size: 15px; color: #fff; }
  label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 4px; }
  input[type="file"], input[type="number"], select {
    width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: #101620; color: var(--text); font-size: 13px;
  }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .btn { width: 100%; margin-top: 14px; padding: 10px 14px; border: 0; border-radius: 8px; background: var(--accent); color: #fff; font-weight: 600; cursor: pointer; font-size: 14px; }
  .btn:disabled { opacity: 0.5; cursor: wait; }
  .btn.secondary { background: #263347; margin-top: 8px; }
  .btn.green { background: var(--accent2); }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .metric { background: #111822; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .metric .v { font-size: 16px; font-weight: 700; margin-top: 4px; }
  .viewer-tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  .vtab { padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); background: #111822; color: var(--muted); cursor: pointer; font-size: 12px; }
  .vtab.active { background: #263a57; color: #fff; border-color: var(--accent); }
  .preview { width: 100%; max-height: 620px; object-fit: contain; background: #0c1016; border: 1px solid var(--border); border-radius: 8px; }
  .downloads { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  .dl { padding: 7px 11px; border-radius: 7px; background: #1f2b3d; border: 1px solid var(--border); color: var(--text); text-decoration: none; font-size: 12px; font-weight: 600; }
  .dl:hover { border-color: var(--accent); }
  .slice-bar { display: flex; gap: 10px; align-items: center; margin-top: 12px; padding: 10px; background: #111822; border: 1px solid var(--border); border-radius: 8px; }
  .slice-bar input[type="range"] { flex: 1; }
  pre { background: #0c1016; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; overflow-x: auto; max-height: 220px; color: #b9d1f4; }
  .hidden { display: none !important; }
  .status { font-size: 12px; color: var(--muted); margin-top: 8px; min-height: 18px; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>CornerScan <span style="font-weight:400;">| 3-Wall Calibration Corner Digitizer</span></h1>
  </div>
  <div class="tabs">
    <button class="tab active" onclick="switchMode('scan', this)">Scan Object</button>
    <button class="tab" onclick="switchMode('rig', this)">Generate Rig</button>
  </div>
</header>

<main id="mode-scan">
  <div class="card">
    <h2>1. Upload Photos</h2>
    <label>Top View (XY floor)</label>
    <input type="file" id="f_top" accept="image/*">
    <label>Front View (XZ wall)</label>
    <input type="file" id="f_front" accept="image/*">
    <label>Side View (YZ wall)</label>
    <input type="file" id="f_side" accept="image/*">
    <details style="margin-top:10px;">
      <summary style="cursor:pointer;font-size:12px;color:var(--muted);">Optional: Empty-rig & flipped views</summary>
      <label>Empty Top (for background subtraction)</label>
      <input type="file" id="f_empty_top" accept="image/*">
      <label>Empty Front</label>
      <input type="file" id="f_empty_front" accept="image/*">
      <label>Empty Side</label>
      <input type="file" id="f_empty_side" accept="image/*">
    </details>
    <div class="row">
      <div>
        <label>Scale (px / mm)</label>
        <select id="px_per_mm">
          <option value="5">5 px/mm (0.20 mm/px)</option>
          <option value="10" selected>10 px/mm (0.10 mm/px)</option>
          <option value="20">20 px/mm (0.05 mm/px)</option>
        </select>
      </div>
      <div>
        <label>Visual Hull STL</label>
        <select id="build_hull">
          <option value="1" selected>Enabled</option>
          <option value="0">Disabled (faster)</option>
        </select>
      </div>
    </div>
    <button class="btn" id="btn_scan" onclick="runScan()">Scan & Rectify</button>
    <div class="status" id="scan_status">Ready.</div>
  </div>

  <div class="card">
    <h2>2. Ortho Blueprints, Slices & CAD Exports</h2>
    <div class="metrics" id="metrics_box">
      <div class="metric"><div class="k">Rig Tier</div><div class="v" id="m_rig">—</div></div>
      <div class="metric"><div class="k">Backing BBox (mm)</div><div class="v" id="m_bbox">—</div></div>
      <div class="metric"><div class="k">3D Hull BBox (mm)</div><div class="v" id="m_hull">—</div></div>
      <div class="metric"><div class="k">Mean RMSE</div><div class="v" id="m_rmse">—</div></div>
    </div>

    <div class="viewer-tabs" id="viewer_tabs"></div>
    <img class="preview" id="preview_img" alt="Scan preview will appear here">

    <div class="slice-bar hidden" id="slice_bar">
      <strong style="font-size:12px;">Parallax Slice:</strong>
      <select id="slice_view" style="width:120px;">
        <option value="top">Top (Z)</option>
        <option value="front">Front (Y)</option>
        <option value="side">Side (X)</option>
      </select>
      <input type="range" id="slice_offset" min="0" max="120" step="0.5" value="15" oninput="document.getElementById('slice_val').textContent=this.value+' mm'">
      <span id="slice_val" style="min-width:56px;font-size:12px;font-weight:700;">15 mm</span>
      <button class="btn" style="width:auto;margin:0;padding:6px 12px;font-size:12px;" onclick="runSlice()">Slice</button>
    </div>

    <div class="downloads" id="downloads_box"></div>
    <div class="slice-bar hidden" id="verify_bar">
      <strong style="font-size:12px;">CAD→Photo Verify (.stl):</strong>
      <input type="file" id="f_cad_stl" accept=".stl" style="flex:1;width:auto;">
      <button class="btn green" style="width:auto;margin:0;padding:6px 12px;font-size:12px;" onclick="runVerifyCad()">Overlay STL</button>
    </div>
    <button class="btn secondary hidden" id="btn_copy_prompt" onclick="copyAiPrompt()">Copy AI CAD Modeling Prompt</button>
    <pre id="json_out" class="hidden"></pre>
  </div>
</main>

<main id="mode-rig" class="hidden">
  <div class="card">
    <h2>Generate Calibration Corner</h2>
    <label>Inner Size (mm)</label>
    <select id="rig_size">
      <option value="120" selected>S120 (120×120×120 mm — fits A4)</option>
      <option value="200">M200 (200×200×200 mm)</option>
      <option value="300">L300 (300×300×300 mm — tiled A4)</option>
    </select>
    <label>Plywood Thickness (mm, for laser DXF/SVG)</label>
    <input type="number" id="rig_thick" value="3.0" min="1.0" max="20.0" step="0.5">
    <button class="btn green" onclick="generateRig()">Generate PDF / DXF / SVG</button>
    <div class="status" id="rig_status"></div>
  </div>
  <div class="card">
    <h2>Download Rig Files</h2>
    <p style="font-size:13px;color:var(--muted);line-height:1.5;">
      Print the PDF at <b>100% / Actual Size</b> (verify the 50 mm check bar with a ruler), or load the DXF/SVG in LightBurn/LaserGRBL (layers: <code>CUT</code>, <code>ENGRAVE_MARKERS</code>, <code>ENGRAVE_TICKS</code>).
    </p>
    <div class="downloads" id="rig_downloads"></div>
  </div>
</main>

<script>
let lastScan = null;

function switchMode(mode, btn) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('mode-scan').classList.toggle('hidden', mode !== 'scan');
  document.getElementById('mode-rig').classList.toggle('hidden', mode !== 'rig');
}

function readFileB64(inputId) {
  return new Promise((resolve) => {
    const el = document.getElementById(inputId);
    if (!el || !el.files || !el.files[0]) return resolve(null);
    const fr = new FileReader();
    fr.onload = () => resolve({ name: el.files[0].name, data: fr.result.split(',')[1] });
    fr.readAsDataURL(el.files[0]);
  });
}

async function runScan() {
  const btn = document.getElementById('btn_scan');
  const st = document.getElementById('scan_status');
  btn.disabled = true;
  st.textContent = 'Calibrating & ortho-rectifying (may take 15-45s)...';
  try {
    const payload = {
      px_per_mm: parseFloat(document.getElementById('px_per_mm').value),
      build_visual_hull: document.getElementById('build_hull').value === '1',
      views: {},
      empty_views: {}
    };
    for (const k of ['top', 'front', 'side']) {
      const f = await readFileB64('f_' + k);
      if (f) payload.views[k] = f;
      const ef = await readFileB64('f_empty_' + k);
      if (ef) payload.empty_views[k] = ef;
    }
    if (Object.keys(payload.views).length === 0) {
      st.textContent = 'Please select at least one photo.';
      btn.disabled = false;
      return;
    }
    const resp = await fetch('/api/scan', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Scan failed');
    lastScan = data;
    renderScanResult(data);
    st.textContent = 'Done.';
  } catch (e) {
    st.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

function renderScanResult(data) {
  document.getElementById('m_rig').textContent = data.rig_size_mm + ' mm';
  const b = data.backing_plane_3d_bbox_mm;
  document.getElementById('m_bbox').textContent = `${b.size_x_mm} × ${b.size_y_mm} × ${b.size_z_mm}`;
  const h = data.estimated_3d_bbox_mm;
  document.getElementById('m_hull').textContent = `${h.size_x_mm} × ${h.size_y_mm} × ${h.size_z_mm}`;
  const rmses = Object.values(data.views).map(v => v.reprojection_rmse_mm);
  document.getElementById('m_rmse').textContent = (rmses.reduce((a,b)=>a+b,0)/rmses.length).toFixed(3) + ' mm';

  const tabs = document.getElementById('viewer_tabs');
  tabs.innerHTML = '';
  const imgs = [];
  if (data.blueprint_zoom_sheet_png) imgs.push(['Zoom Sheet', data.blueprint_zoom_sheet_png]);
  if (data.blueprint_slices_sheet_png) imgs.push(['Auto Slices', data.blueprint_slices_sheet_png]);
  if (data.blueprint_sheet_png) imgs.push(['Full Sheet', data.blueprint_sheet_png]);
  for (const [vn, vi] of Object.entries(data.views)) {
    imgs.push([vn.toUpperCase(), vi.files.ortho_annotated_png]);
    if (vi.outer_face_parallax_corrected) imgs.push([vn.toUpperCase() + ' Outer', vi.outer_face_parallax_corrected.ortho_annotated_png]);
  }
  imgs.forEach(([label, path], i) => {
    const btn = document.createElement('button');
    btn.className = 'vtab' + (i === 0 ? ' active' : '');
    btn.textContent = label;
    btn.onclick = () => {
      document.querySelectorAll('.vtab').forEach(x => x.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('preview_img').src = '/file?path=' + encodeURIComponent(path) + '&t=' + Date.now();
    };
    tabs.appendChild(btn);
  });
  if (imgs.length > 0) {
    document.getElementById('preview_img').src = '/file?path=' + encodeURIComponent(imgs[0][1]) + '&t=' + Date.now();
  }

  const dl = document.getElementById('downloads_box');
  dl.innerHTML = '';
  const addDl = (lbl, path) => {
    if (!path) return;
    const a = document.createElement('a');
    a.className = 'dl'; a.textContent = lbl;
    a.href = '/file?download=1&path=' + encodeURIComponent(path);
    dl.appendChild(a);
  };
  addDl('measurements.json', data.measurements_json);
  if (data.visual_hull && data.visual_hull.stl_path) addDl('visual_hull.stl', data.visual_hull.stl_path);
  for (const [vn, vi] of Object.entries(data.views)) {
    addDl(vn + '.dxf', vi.files.dxf);
    addDl(vn + '.svg', vi.files.svg);
  }

  document.getElementById('slice_bar').classList.remove('hidden');
  document.getElementById('verify_bar').classList.remove('hidden');
  document.getElementById('slice_offset').max = data.rig_size_mm;
  document.getElementById('btn_copy_prompt').classList.remove('hidden');
  const jo = document.getElementById('json_out');
  jo.classList.remove('hidden');
  jo.textContent = JSON.stringify({
    backing_bbox_mm: data.backing_plane_3d_bbox_mm,
    hull_bbox_mm: data.estimated_3d_bbox_mm,
    views: Object.fromEntries(Object.entries(data.views).map(([k, v]) => [k, {
      rmse_mm: v.reprojection_rmse_mm, bbox_mm: v.bbox_on_backing_plane_mm, holes: v.holes
    }]))
  }, null, 2);
}

async function runSlice() {
  if (!lastScan) return;
  const view = document.getElementById('slice_view').value;
  const offset = parseFloat(document.getElementById('slice_offset').value);
  const st = document.getElementById('scan_status');
  st.textContent = `Slicing ${view} at ${offset} mm...`;
  const resp = await fetch('/api/slice', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ view, offset_mm: offset })
  });
  const data = await resp.json();
  if (resp.ok) {
    document.getElementById('preview_img').src = '/file?path=' + encodeURIComponent(data.annotated_png) + '&t=' + Date.now();
    st.textContent = `Slice ${view} @ ${offset} mm: bbox ${data.bbox_mm.width_mm} × ${data.bbox_mm.height_mm} mm`;
  } else {
    st.textContent = 'Slice error: ' + data.error;
  }
}

async function runVerifyCad() {
  const f = await readFileB64('f_cad_stl');
  if (!f) { document.getElementById('scan_status').textContent = 'Select a .stl file first.'; return; }
  const st = document.getElementById('scan_status');
  st.textContent = 'Projecting CAD STL onto original photos...';
  const resp = await fetch('/api/verify-cad', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ stl: f })
  });
  const data = await resp.json();
  if (resp.ok) {
    document.getElementById('preview_img').src = '/file?path=' + encodeURIComponent(data.cad_overlay_sheet_png) + '&t=' + Date.now();
    st.textContent = `CAD Overlay: IoU=${(data.mean_silhouette_iou*100).toFixed(1)}%, MeanEdgeErr=${data.mean_edge_error_mm} mm`;
  } else {
    st.textContent = 'Verify error: ' + data.error;
  }
}

function copyAiPrompt() {
  if (!lastScan) return;
  const txt = `Model this digitized physical object in CAD (SolidCraft or kompasVibe) using CornerScan results:\\n` +
    `- Backing 3D BBox (mm): ${JSON.stringify(lastScan.backing_plane_3d_bbox_mm)}\\n` +
    `- Measurements JSON: ${lastScan.measurements_json}\\n` +
    `- Visual Hull STL: ${lastScan.visual_hull?.stl_path || 'N/A'}\\n` +
    `- Blueprint sheet (1 px = ${lastScan.mm_per_px} mm): ${lastScan.blueprint_zoom_sheet_png || lastScan.blueprint_sheet_png}`;
  navigator.clipboard.writeText(txt);
  document.getElementById('scan_status').textContent = 'AI prompt copied to clipboard!';
}

async function generateRig() {
  const size = parseFloat(document.getElementById('rig_size').value);
  const thick = parseFloat(document.getElementById('rig_thick').value);
  const st = document.getElementById('rig_status');
  st.textContent = 'Generating PDF, DXF, SVG...';
  const resp = await fetch('/api/rig', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ size_mm: size, thickness_mm: thick })
  });
  const data = await resp.json();
  const box = document.getElementById('rig_downloads');
  box.innerHTML = '';
  for (const [k, p] of Object.entries(data)) {
    const a = document.createElement('a');
    a.className = 'dl'; a.textContent = k.toUpperCase();
    a.href = '/file?download=1&path=' + encodeURIComponent(p);
    box.appendChild(a);
  }
  st.textContent = 'Generated successfully.';
}
</script>
</body>
</html>
"""


class CornerScanHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/file":
            qs = urllib.parse.parse_qs(parsed.query)
            file_p = Path(qs.get("path", [""])[0]).resolve()
            # Restrict file serving strictly to _WORK_ROOT or scans/rigs under cwd
            allowed_roots = [_WORK_ROOT.resolve(), Path.cwd().resolve()]
            if not any(str(file_p).startswith(str(r)) for r in allowed_roots) or not file_p.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ext = file_p.suffix.lower()
            ctype = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".svg": "image/svg+xml",
                ".pdf": "application/pdf",
                ".json": "application/json",
            }.get(ext, "application/octet-stream")
            data = file_p.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            if qs.get("download", ["0"])[0] == "1":
                self.send_header("Content-Disposition", f'attachment; filename="{file_p.name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/scan":
            try:
                job_dir = Path(tempfile.mkdtemp(prefix="scan_", dir=_WORK_ROOT))
                in_dir = job_dir / "input"
                out_dir = job_dir / "output"
                in_dir.mkdir(parents=True, exist_ok=True)
                views: Dict[str, Path] = {}
                empty_views: Dict[str, Path] = {}
                for k, obj in body.get("views", {}).items():
                    p = in_dir / f"{k}_{Path(obj['name']).name}"
                    p.write_bytes(base64.b64decode(obj["data"]))
                    views[k] = p
                for k, obj in body.get("empty_views", {}).items():
                    p = in_dir / f"empty_{k}_{Path(obj['name']).name}"
                    p.write_bytes(base64.b64decode(obj["data"]))
                    empty_views[k] = p

                res = scan_object(
                    views=views,
                    output_dir=out_dir,
                    empty_views=empty_views,
                    px_per_mm=float(body.get("px_per_mm", 10.0)),
                    build_visual_hull=bool(body.get("build_visual_hull", True)),
                )
                with _STATE_LOCK:
                    _LAST_SCAN.clear()
                    _LAST_SCAN["result"] = res
                    _LAST_SCAN["views"] = views
                    _LAST_SCAN["out_dir"] = out_dir
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if self.path == "/api/slice":
            try:
                with _STATE_LOCK:
                    res = _LAST_SCAN.get("result")
                    views = _LAST_SCAN.get("views", {})
                    out_dir = _LAST_SCAN.get("out_dir")
                if not res:
                    self._send_json({"error": "Run a scan first."}, status=400)
                    return
                view = body.get("view", "top")
                if view not in views:
                    self._send_json({"error": f"View '{view}' was not uploaded."}, status=400)
                    return
                offset = float(body.get("offset_mm", 0.0))
                px_per_mm = float(res["px_per_mm"])
                bgr, _ = load_image_and_exif(views[view])
                calib = solve_camera_pose(views[view], bgr)
                plane: PlaneName = calib.primary_plane
                rect, _ = rectify_plane(bgr, calib, plane=plane, offset_mm=offset, px_per_mm=px_per_mm, margin_mm=15.0)
                mask = segment_object(rect, calib.rig_spec, plane, px_per_mm=px_per_mm, margin_mm=15.0, calib=calib, offset_mm=offset)
                feat = extract_view_features(rect, mask, calib.rig_spec, plane, f"slice_{view}", offset, px_per_mm, margin_mm=15.0)
                ann = render_annotated_ortho(rect, feat, margin_mm=15.0)
                ann_p = out_dir / f"ui_slice_{view}_{offset:.1f}.png"
                cv2.imwrite(str(ann_p), ann)
                self._send_json({"annotated_png": str(ann_p), "bbox_mm": feat.bbox_mm})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if self.path == "/api/verify-cad":
            try:
                with _STATE_LOCK:
                    out_dir = _LAST_SCAN.get("out_dir")
                if not out_dir:
                    self._send_json({"error": "Run a scan first."}, status=400)
                    return
                stl_obj = body.get("stl")
                if not stl_obj:
                    self._send_json({"error": "Missing stl file."}, status=400)
                    return
                stl_p = Path(out_dir) / Path(stl_obj["name"]).name
                stl_p.write_bytes(base64.b64decode(stl_obj["data"]))
                res = verify_cad_against_scan(out_dir, stl_p)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if self.path == "/api/rig":
            try:
                rig_dir = _WORK_ROOT / "rigs_generated"
                rig_dir.mkdir(parents=True, exist_ok=True)
                size_mm = float(body.get("size_mm", 120.0))
                thick_mm = float(body.get("thickness_mm", 3.0))
                spec = build_rig_spec(size_mm)
                t_tag = f"{thick_mm:g}mm".replace(".", "_")
                pdf_p = generate_printable_pdf(spec, rig_dir / f"rig_{spec.tier_name}_print_A4.pdf")
                dxf_p = generate_laser_dxf(spec, rig_dir / f"rig_{spec.tier_name}_laser_{t_tag}.dxf", thickness_mm=thick_mm)
                svg_p = generate_laser_svg(spec, rig_dir / f"rig_{spec.tier_name}_laser_{t_tag}.svg", thickness_mm=thick_mm)
                self._send_json({"pdf_a4": str(pdf_p), "laser_dxf": str(dxf_p), "laser_svg": str(svg_p)})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def launch_gui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    _WORK_ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), CornerScanHandler)
    url = f"http://{host}:{port}"
    print(f"CornerScan Web UI running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down CornerScan Web UI.")
        server.server_close()
