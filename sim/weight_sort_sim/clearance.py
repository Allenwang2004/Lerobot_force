"""Coarse collision check of planned motions against the boxes on the table.

Boxes are cylinders of the lid radius. Checked per frame:

- while a box is held, the held box (hanging half a body height below the TCP) against the stack and
  both zones;
- during free transits, the TCP point (with ``jaw_margin``) against the same.

The arm links themselves are not checked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import Kinematics
from .layout import TaskLayout


@dataclass
class Hit:
    segment: str
    frame: int
    depth_m: float
    tcp: np.ndarray


def obstacles(
    layout: TaskLayout, n_left_in_stack: int, n_in_zone: dict[str, int]
) -> list[tuple[np.ndarray, float]]:
    """(xy centre, top z) of every non-empty pile: the stack (on its riser) and the zones."""
    out = []
    if n_left_in_stack:
        out.append((layout.stack_xy, layout.box_bottom_z(n_left_in_stack, on_riser=True)))
    out += [
        (layout.zone_xy(side), layout.box_bottom_z(n, on_riser=False)) for side, n in n_in_zone.items() if n
    ]
    return out


def check_segment(
    kin: Kinematics,
    layout: TaskLayout,
    name: str,
    targets: np.ndarray,
    piles: list[tuple[np.ndarray, float]],
    holding: bool,
    jaw_margin: float = 0.01,
) -> Hit | None:
    """Deepest penetration along ``targets`` (N, 6 real units), or None if clear."""
    r = layout.box.lid_radius
    reach = 2 * r if holding else r + jaw_margin
    worst = None
    for i, q in enumerate(targets):
        tcp = kin.fk(np.deg2rad(q[:5]))[:3, 3]
        bottom = tcp[2] - (0.5 * layout.box.body_height if holding else 0.0)
        for xy, top in piles:
            if np.linalg.norm(tcp[:2] - xy) < reach and bottom < top:
                depth = top - bottom
                if worst is None or depth > worst.depth_m:
                    worst = Hit(name, i, float(depth), tcp)
    return worst
