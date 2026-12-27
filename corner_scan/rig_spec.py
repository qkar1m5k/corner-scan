"""Specification for 3-wall calibration corner rigs, coordinate systems, and ArUco marker layouts.

Coordinate system (right-handed, millimeters):
- Origin (0, 0, 0) is the exact inner bottom corner where all three internal faces meet.
- Floor (plane 'XY', view 'top'):   Z = 0, X in [0, S], Y in [0, S]
- Back wall (plane 'XZ', view 'front'): Y = 0, X in [0, S], Z in [0, S]
- Left wall (plane 'YZ', view 'side'):  X = 0, Y in [0, S], Z in [0, S]

Each standard tier (120, 200, 300 mm) owns a disjoint block of DICT_4X4_250 marker IDs,
allowing automatic detection of both rig size and plane orientation from photos alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np

PlaneName = Literal["XY", "XZ", "YZ"]
ViewName = Literal["top", "front", "side"]

PLANE_TO_VIEW: Dict[PlaneName, ViewName] = {
    "XY": "top",
    "XZ": "front",
    "YZ": "side",
}
VIEW_TO_PLANE: Dict[ViewName, PlaneName] = {
    "top": "XY",
    "front": "XZ",
    "side": "YZ",
}


@dataclass(frozen=True)
class MarkerSpec:
    """One ArUco marker placed on a plane in local 2D (u, v) and 3D (X, Y, Z) coordinates."""

    marker_id: int
    plane: PlaneName
    u_min: float
    v_min: float
    size_mm: float

    @property
    def corners_2d(self) -> np.ndarray:
        """Return 4 corners in OpenCV ArUco order (TL, TR, BR, BL) in local plane (u, v).

        For XY (u=X, v=Y) and YZ (u=Y, v=Z), the camera looking into the inner corner sees
        +u going right and +v going up.
        For XZ (u=X, v=Z), the camera looking from +Y toward Y=0 with +Z up sees -X going right
        and +Z going up, so the marker is oriented with TL at (u_min + s, v_min + s) and
        TR at (u_min, v_min + s) — completely unmirrored from the camera's viewpoint.
        """
        s = self.size_mm
        if self.plane == "XZ":
            return np.array(
                [
                    [self.u_min + s, self.v_min + s],
                    [self.u_min, self.v_min + s],
                    [self.u_min, self.v_min],
                    [self.u_min + s, self.v_min],
                ],
                dtype=np.float64,
            )
        return np.array(
            [
                [self.u_min, self.v_min + s],
                [self.u_min + s, self.v_min + s],
                [self.u_min + s, self.v_min],
                [self.u_min, self.v_min],
            ],
            dtype=np.float64,
        )

    @property
    def corners_3d(self) -> np.ndarray:
        """Return the 4 marker corners in 3D rig coordinates (X, Y, Z) in mm."""
        uv = self.corners_2d
        return plane_uv_to_3d(self.plane, uv)


@dataclass(frozen=True)
class RigSpec:
    """Full geometric and marker layout specification for a 3-wall calibration corner."""

    size_mm: float
    tier_name: str
    base_id: int
    marker_size_mm: float
    margin_mm: float
    markers: Tuple[MarkerSpec, ...]

    @property
    def clean_workzone_mm(self) -> float:
        """Size of the marker-free inner workzone starting from (0, 0)."""
        return self.size_mm - self.marker_size_mm - self.margin_mm * 2.0

    def markers_for_plane(self, plane: PlaneName) -> List[MarkerSpec]:
        return [m for m in self.markers if m.plane == plane]

    def marker_by_id(self, marker_id: int) -> MarkerSpec | None:
        for m in self.markers:
            if m.marker_id == marker_id:
                return m
        return None


def plane_uv_to_3d(plane: PlaneName, uv: np.ndarray, offset_mm: float = 0.0) -> np.ndarray:
    """Convert 2D (u, v) coordinates on a rig plane (+ optional normal offset) to 3D (X, Y, Z).

    Convention when looking straight into each inner face from the open side:
    - XY (top view):   u = X (right), v = Y (up/away from bottom edge toward XZ wall? Wait: let's keep standard!)
      Let's define consistent 2D axes on every face so (0, 0) is the bottom-left inner corner:
      - XY (top, looking -Z):   u = X, v = Y, Z = offset_mm
      - XZ (front, looking -Y): u = X, v = Z, Y = offset_mm
      - YZ (side, looking -X):  u = Y, v = Z, X = offset_mm
    """
    uv = np.asarray(uv, dtype=np.float64)
    u = uv[..., 0]
    v = uv[..., 1]
    off = np.full_like(u, float(offset_mm))
    if plane == "XY":
        return np.stack([u, v, off], axis=-1)
    if plane == "XZ":
        return np.stack([u, off, v], axis=-1)
    if plane == "YZ":
        return np.stack([off, u, v], axis=-1)
    raise ValueError(f"Unknown plane: {plane}")


def points_3d_to_plane_uv(plane: PlaneName, pts3d: np.ndarray) -> np.ndarray:
    """Project 3D (X, Y, Z) points orthogonally onto plane (u, v)."""
    pts3d = np.asarray(pts3d, dtype=np.float64)
    if plane == "XY":
        return pts3d[..., :2]
    if plane == "XZ":
        return pts3d[..., [0, 2]]
    if plane == "YZ":
        return pts3d[..., [1, 2]]
    raise ValueError(f"Unknown plane: {plane}")


# Disjoint ID ranges for automatic tier identification in DICT_4X4_250
TIER_CONFIGS = {
    120.0: {"name": "S120", "base_id": 0, "marker_size_mm": 12.0, "margin_mm": 4.0, "count_per_edge": 5},
    200.0: {"name": "M200", "base_id": 90, "marker_size_mm": 16.0, "margin_mm": 5.0, "count_per_edge": 6},
    300.0: {"name": "L300", "base_id": 180, "marker_size_mm": 20.0, "margin_mm": 6.0, "count_per_edge": 6},
}


def build_rig_spec(size_mm: float = 120.0) -> RigSpec:
    """Build a RigSpec for a standard tier (120, 200, 300) or custom size."""
    rounded = float(round(size_mm))
    if rounded in TIER_CONFIGS:
        cfg = TIER_CONFIGS[rounded]
        name = cfg["name"]
        base_id = cfg["base_id"]
        m_size = cfg["marker_size_mm"]
        margin = cfg["margin_mm"]
        count = cfg["count_per_edge"]
    else:
        name = f"C{int(rounded)}"
        base_id = 180 if rounded >= 250 else (90 if rounded >= 160 else 0)
        m_size = round(max(10.0, min(24.0, rounded * 0.08)), 1)
        margin = round(max(3.0, m_size * 0.3), 1)
        count = 5 if rounded < 180 else 6

    markers: List[MarkerSpec] = []
    planes: Tuple[PlaneName, ...] = ("XY", "XZ", "YZ")
    # Reserve up to 20 IDs per plane (fits cleanly within 90 IDs/tier = 30 per plane)
    plane_stride = 20

    high_pos = size_mm - margin - m_size
    start_pos = margin + 4.0  # keep slight clearance right at the 0 wall joint

    # Compute evenly spaced positions from start_pos to high_pos along an edge
    positions = np.linspace(start_pos, high_pos, count)

    for p_idx, plane in enumerate(planes):
        p_base = base_id + p_idx * plane_stride
        idx = 0
        # Top edge strip: v = high_pos, u varies from start_pos to high_pos
        for u_pos in positions:
            markers.append(
                MarkerSpec(
                    marker_id=p_base + idx,
                    plane=plane,
                    u_min=float(round(u_pos, 3)),
                    v_min=float(round(high_pos, 3)),
                    size_mm=m_size,
                )
            )
            idx += 1

        # Right edge strip: u = high_pos, v varies from start_pos up to (excluding) high_pos
        for v_pos in positions[:-1]:
            markers.append(
                MarkerSpec(
                    marker_id=p_base + idx,
                    plane=plane,
                    u_min=float(round(high_pos, 3)),
                    v_min=float(round(v_pos, 3)),
                    size_mm=m_size,
                )
            )
            idx += 1

    return RigSpec(
        size_mm=float(size_mm),
        tier_name=name,
        base_id=base_id,
        marker_size_mm=m_size,
        margin_mm=margin,
        markers=tuple(markers),
    )


def infer_rig_size_from_ids(marker_ids: List[int]) -> float:
    """Infer standard rig size (120, 200, or 300 mm) by voting across detected marker IDs."""
    if not marker_ids:
        return 120.0
    votes = {120.0: 0, 200.0: 0, 300.0: 0}
    for mid in marker_ids:
        if 0 <= mid < 90:
            votes[120.0] += 1
        elif 90 <= mid < 180:
            votes[200.0] += 1
        elif 180 <= mid < 250:
            votes[300.0] += 1
    return max(votes.items(), key=lambda kv: kv[1])[0]
