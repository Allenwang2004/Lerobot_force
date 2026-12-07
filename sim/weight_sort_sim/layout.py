"""Geometry of the stacked-box weight-sorting task, in the URDF ``base_link`` frame of the SO-101.

Frame: x forward (the direction the arm points at shoulder_pan = 0), y to the robot's left
(seen from behind the robot), z up; origin at the URDF ``base_link`` origin. The bottom of the
base sits at z = ``BASE_BOTTOM_Z``; the table is assumed to be at that height.

Task (2026-12-06): four boxes stacked on a riser straight ahead of the robot; the program weighs
each one; heavy boxes are stacked two high on the right, light ones two high on the left.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Front edge and bottom of the base meshes (base_so101_v2 + base_motor_holder_so101_v1) in the
# URDF base_link frame, computed from the STL files of so101_new_calib.urdf.
BASE_FRONT_EDGE_X = 0.0646
BASE_BOTTOM_Z = -0.0024

SIDES = ("left", "right")


# Visual only: how full the 30 g and 50 g boxes are with beans. Placeholder values, not measured.
ASSUMED_BEAN_FILL = {30: 0.35, 50: 0.7}


@dataclass(frozen=True)
class BoxSpec:
    """A round box: a body with a wider lid on top. Lengths in m, mass in kg."""

    body_radius: float = 0.029  # 5.8 cm diameter (user, 2026-12-07; was 6 cm, neither measured)
    body_height: float = 0.019
    lid_radius: float = 0.0325  # 6.5 cm diameter (user, 2026-12-07; was 7 cm, neither measured)
    lid_height: float = 0.011

    @property
    def height(self) -> float:
        return self.body_height + self.lid_height


@dataclass(frozen=True)
class TaskLayout:
    """Where the stack and the two place zones are. Lengths in m."""

    box: BoxSpec = field(default_factory=BoxSpec)
    n_boxes: int = 4
    masses_kg: tuple[float, ...] = (0.030, 0.030, 0.050, 0.050)  # two light, two heavy
    heavy_side: str = "right"
    # Stack centre: 25 cm in front of the base's front edge, straight ahead (as in E033).
    stack_distance_from_base_edge: float = 0.25
    # Zones 15 cm to each side of the stack and 5.5 cm further from the base (2026-12-07), so the left
    # zone's riser (8 cm square) stays clear of the box held at the weighing pose (body centre about
    # x 25 cm, y 15 cm; lid radius 3.5 cm): riser near edge at x 33 cm, 4.5 cm past the lid.
    # Both risers stay on the workshop mat (x 13.3-43.8 cm, y -24.9..20.8 cm in the URDF base frame).
    zone_lateral_offset: float = 0.15
    zone_back_offset: float = 0.055
    riser_height: float = 0.03  # under the stack and under each zone (zones since 2026-12-07)
    # About the body diameter (user, 2026-12-07; not measured). At 8 cm the jaws' thick base came
    # down on it when gripping the bottom box.
    riser_size_xy: tuple[float, float] = (0.06, 0.06)
    table_z: float = BASE_BOTTOM_Z

    def __post_init__(self) -> None:
        if self.heavy_side not in SIDES:
            raise ValueError(f"heavy_side must be one of {SIDES}")
        if len(self.masses_kg) != self.n_boxes:
            raise ValueError("one mass per box")

    def bean_fill_for_mass(self, mass_kg: float) -> float:
        """Visual bean fill (0-1 of the box height): ASSUMED until measured on the real boxes."""
        return ASSUMED_BEAN_FILL.get(round(mass_kg * 1000), 0.5)

    @property
    def stack_xy(self) -> np.ndarray:
        return np.array([BASE_FRONT_EDGE_X + self.stack_distance_from_base_edge, 0.0])

    def zone_xy(self, side: str) -> np.ndarray:
        """Centre of a place zone; left is +y."""
        sign = {"left": 1.0, "right": -1.0}[side]
        return self.stack_xy + np.array([self.zone_back_offset, sign * self.zone_lateral_offset])

    def side_for_mass(self, mass_kg: float) -> str:
        """Heavier than the midpoint of the two masses goes to ``heavy_side``."""
        threshold = 0.5 * (min(self.masses_kg) + max(self.masses_kg))
        light_side = SIDES[1] if self.heavy_side == SIDES[0] else SIDES[0]
        return self.heavy_side if mass_kg > threshold else light_side

    def box_bottom_z(self, level: int, on_riser: bool) -> float:
        """Bottom of the box at ``level`` (0 = lowest) of a stack."""
        base = self.table_z + (self.riser_height if on_riser else 0.0)
        return base + level * self.box.height

    def body_centre(self, xy: np.ndarray, level: int, on_riser: bool) -> np.ndarray:
        """Grasp point: middle of the body (below the lid) of the box at ``level``. (3,) m."""
        z = self.box_bottom_z(level, on_riser) + 0.5 * self.box.body_height
        return np.array([xy[0], xy[1], z])

    def stack_grasp_point(self, n_left_in_stack: int) -> np.ndarray:
        """Body centre of the top box while ``n_left_in_stack`` boxes are still stacked."""
        if not 1 <= n_left_in_stack <= self.n_boxes:
            raise ValueError(f"n_left_in_stack must be 1..{self.n_boxes}")
        return self.body_centre(self.stack_xy, n_left_in_stack - 1, on_riser=True)

    def clear_tcp_z(self, n_left_in_stack: int, n_in_zone: dict[str, int], margin: float = 0.02) -> float:
        """Lowest TCP height (m) at which a held box clears the stack and both zones.

        The TCP grips the middle of the body, so the held box hangs half a body height below it.
        """
        tops = [self.table_z + self.riser_height + n_left_in_stack * self.box.height]
        tops += [self.table_z + self.riser_height + n * self.box.height for n in n_in_zone.values()]
        return max(tops) + 0.5 * self.box.body_height + margin

    def zone_place_point(self, side: str, n_already: int) -> np.ndarray:
        """Body centre of a box placed on top of ``n_already`` boxes in a zone."""
        return self.body_centre(self.zone_xy(side), n_already, on_riser=True)


@dataclass(frozen=True)
class Trial:
    """One pick-weigh-place cycle of a session."""

    index: int
    box: int  # index into the stack order, 0 = top
    mass_kg: float
    side: str
    n_left_in_stack: int  # boxes still stacked before this pick (top one is picked)
    n_already_in_zone: int  # boxes already in the target zone before this place


def session_schedule(layout: TaskLayout, stack_masses: list[float]) -> list[Trial]:
    """Trials for unstacking ``stack_masses`` (top first) and sorting them by mass."""
    if sorted(stack_masses) != sorted(layout.masses_kg):
        raise ValueError("stack_masses must be a permutation of layout.masses_kg")
    in_zone = dict.fromkeys(SIDES, 0)
    trials = []
    for i, mass in enumerate(stack_masses):
        side = layout.side_for_mass(mass)
        trials.append(Trial(i, i, mass, side, layout.n_boxes - i, in_zone[side]))
        in_zone[side] += 1
    return trials


def random_stack(layout: TaskLayout, rng: np.random.Generator) -> list[float]:
    """Masses of the stack from top to bottom, shuffled."""
    return [float(m) for m in rng.permutation(np.array(layout.masses_kg))]
