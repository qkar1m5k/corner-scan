"""Command-line interface for CornerScan rig generation, object scanning, Web UI, and MCP/Skill setup."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict

from .cv_pipeline import load_image_and_exif, rectify_plane, solve_camera_pose
from .geometry import extract_view_features, render_annotated_ortho, segment_object
from .rig_generator import generate_all_rigs
from .scanner import scan_object
from .verify_cad import verify_cad_against_scan
from .web_ui import launch_gui


def _find_repo_skill_path() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent.parent, here.parent):
        candidate = parent / "skills" / "cornerscan" / "SKILL.md"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not locate skills/cornerscan/SKILL.md in package installation.")


def _install_skill(target: str) -> None:
    src = _find_repo_skill_path()
    home = Path.home()
    presets = {
        "antigravity": home / ".gemini" / "config" / "skills" / "cornerscan" / "SKILL.md",
        "claude": home / ".claude" / "skills" / "cornerscan" / "SKILL.md",
        "cursor": home / ".cursor" / "skills" / "cornerscan" / "SKILL.md",
        "codex": home / ".codex" / "skills" / "cornerscan" / "SKILL.md",
    }
    dst = presets.get(target, Path(target) / "cornerscan" / "SKILL.md")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Installed CornerScan skill to: {dst}")


def _install_mcp(client: str) -> None:
    entry = {
        "command": sys.executable,
        "args": ["-m", "corner_scan.mcp_server"],
    }
    if client == "print":
        print(json.dumps({"mcpServers": {"cornerScan": entry}}, indent=2))
        return

    home = Path.home()
    cfg_paths = {
        "antigravity": home / ".gemini" / "config" / "mcp_config.json",
        "claude-desktop": home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json",
        "claude-code": home / ".claude.json",
        "cursor": home / ".cursor" / "mcp.json",
    }
    cfg_path = cfg_paths[client]
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    data.setdefault("mcpServers", {})["cornerScan"] = entry
    cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Registered 'cornerScan' MCP server in: {cfg_path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="corner-scan", description="3-wall calibration corner reverse-engineering toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. generate-rigs
    p_rig = sub.add_parser("generate-rigs", help="Generate laser-cut DXF/SVG and printable A4 PDF calibration rigs")
    p_rig.add_argument("--out", default="rigs", help="Output directory")
    p_rig.add_argument("--sizes", nargs="+", type=float, default=[120.0, 200.0, 300.0], help="Rig inner sizes in mm")
    p_rig.add_argument("--thicknesses", nargs="+", type=float, default=[3.0, 4.0], help="Plywood thicknesses in mm")

    # 2. scan
    p_scan = sub.add_parser("scan", help="Calibrate, ortho-rectify, extract DXF/measurements and Visual Hull STL")
    p_scan.add_argument("--top", required=False, help="Top view photo (floor XY)")
    p_scan.add_argument("--front", required=False, help="Front view photo (back wall XZ)")
    p_scan.add_argument("--side", required=False, help="Side view photo (left wall YZ)")
    p_scan.add_argument("--bottom", required=False, help="Optional flipped bottom view photo")
    p_scan.add_argument("--back", required=False, help="Optional flipped back view photo")
    p_scan.add_argument("--left", required=False, help="Optional flipped left view photo")
    p_scan.add_argument("--empty-top", required=False, help="Optional empty rig top photo")
    p_scan.add_argument("--empty-front", required=False, help="Optional empty rig front photo")
    p_scan.add_argument("--empty-side", required=False, help="Optional empty rig side photo")
    p_scan.add_argument("--out", required=True, help="Output directory")
    p_scan.add_argument("--rig-size", type=float, default=None, help="Override rig size in mm (auto-detected by default)")
    p_scan.add_argument("--px-per-mm", type=float, default=10.0, help="Output scale (default 10 px/mm -> 1 px = 0.1 mm)")
    p_scan.add_argument("--margin-mm", type=float, default=15.0, help="Canvas margin around [0, S] in mm (default 15.0)")
    p_scan.add_argument("--no-hull", action="store_true", help="Disable 3D Visual Hull STL generation")

    # 3. slice
    p_slice = sub.add_parser("slice", help="Re-rectify one photo at a specific 3D plane offset (parallax correction)")
    p_slice.add_argument("--photo", required=True, help="Input photo path")
    p_slice.add_argument("--offset", type=float, default=0.0, help="Plane offset toward camera in mm")
    p_slice.add_argument("--plane", choices=["XY", "XZ", "YZ"], default=None, help="Target plane override")
    p_slice.add_argument("--out", required=True, help="Output directory")
    p_slice.add_argument("--rig-size", type=float, default=None, help="Rig size override in mm")
    p_slice.add_argument("--px-per-mm", type=float, default=10.0, help="Scale px/mm")
    p_slice.add_argument("--margin-mm", type=float, default=15.0, help="Canvas margin around [0, S] in mm")

    # 4. gui
    p_gui = sub.add_parser("gui", help="Launch local interactive Web UI")
    p_gui.add_argument("--host", default="127.0.0.1")
    p_gui.add_argument("--port", type=int, default=8765)
    p_gui.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")

    # 5. install-skill
    p_skill = sub.add_parser("install-skill", help="Install the CornerScan AI skill into an agent config")
    p_skill.add_argument(
        "--target",
        default="antigravity",
        help="Target preset (antigravity, claude, cursor, codex) or custom skills directory path",
    )

    # 6. install-mcp
    p_mcp = sub.add_parser("install-mcp", help="Register the cornerScan MCP server in an AI client config")
    p_mcp.add_argument(
        "--client",
        choices=["antigravity", "claude-desktop", "claude-code", "cursor", "print"],
        default="print",
        help="Client config to update (or 'print' to print JSON snippet)",
    )

    # 7. verify-cad
    p_ver = sub.add_parser("verify-cad", help="Project an exported CAD .stl back onto original scan photos")
    p_ver.add_argument("--scan-dir", required=True, help="Directory from `corner-scan scan` (has scan_calibrations.json)")
    p_ver.add_argument("--stl", required=True, help="CAD STL file path in mm")
    p_ver.add_argument("--out", default=None, help="Output directory for overlay PNGs")

    args = parser.parse_args()

    if args.cmd == "generate-rigs":
        res = generate_all_rigs(args.out, sizes_mm=args.sizes, thicknesses_mm=args.thicknesses)
        print(json.dumps(res, indent=2))
    elif args.cmd == "scan":
        views: Dict[str, str] = {}
        for k in ("top", "front", "side", "bottom", "back", "left"):
            val = getattr(args, k)
            if val:
                views[k] = val
        if not views:
            parser.error("Provide at least one photo (--top / --front / --side).")
        empty_views = {}
        if args.empty_top:
            empty_views["top"] = args.empty_top
        if args.empty_front:
            empty_views["front"] = args.empty_front
        if args.empty_side:
            empty_views["side"] = args.empty_side
        res = scan_object(
            views=views,
            output_dir=args.out,
            empty_views=empty_views,
            rig_size_mm=args.rig_size,
            px_per_mm=args.px_per_mm,
            margin_mm=args.margin_mm,
            build_visual_hull=not args.no_hull,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "slice":
        import cv2

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        bgr, _ = load_image_and_exif(args.photo)
        calib = solve_camera_pose(args.photo, bgr, rig_size_mm=args.rig_size)
        plane = args.plane or calib.primary_plane
        rect, meta = rectify_plane(
            bgr, calib, plane=plane, offset_mm=args.offset, px_per_mm=args.px_per_mm, margin_mm=args.margin_mm
        )
        mask = segment_object(
            rect, calib.rig_spec, plane, px_per_mm=args.px_per_mm, margin_mm=args.margin_mm, calib=calib, offset_mm=args.offset
        )
        feat = extract_view_features(
            rect, mask, calib.rig_spec, plane, f"slice_{plane}", args.offset, args.px_per_mm, margin_mm=args.margin_mm
        )
        ann = render_annotated_ortho(rect, feat, margin_mm=args.margin_mm)
        raw_p = out_dir / f"slice_{plane}_off{args.offset:g}_raw.png"
        ann_p = out_dir / f"slice_{plane}_off{args.offset:g}_annotated.png"
        cv2.imwrite(str(raw_p), rect)
        cv2.imwrite(str(ann_p), ann)
        print(
            json.dumps(
                {
                    "meta": meta,
                    "bbox_mm": feat.bbox_mm,
                    "holes": [h.__dict__ for h in feat.holes_mm],
                    "raw_png": str(raw_p),
                    "annotated_png": str(ann_p),
                },
                indent=2,
            )
        )
    elif args.cmd == "gui":
        launch_gui(host=args.host, port=args.port, open_browser=not args.no_browser)
    elif args.cmd == "install-skill":
        _install_skill(args.target)
    elif args.cmd == "install-mcp":
        _install_mcp(args.client)
    elif args.cmd == "verify-cad":
        res = verify_cad_against_scan(scan_dir=args.scan_dir, stl_path=args.stl, output_dir=args.out)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
