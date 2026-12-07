"""Checks of the Isaac-free parts of sim/: layout, kinematics, planner, box USDA.

uv run --no-config --no-project --python 3.12 --with numpy --with pytest python -m pytest sim/tests
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weight_sort_sim.box_usda import box_usda  # noqa: E402
from weight_sort_sim.clearance import check_segment, obstacles  # noqa: E402
from weight_sort_sim.kinematics import (  # noqa: E402
    REST_POSE_REAL,
    REST_POSE_SIM,
    Kinematics,
    real_to_sim,
    sim_to_real,
)
from weight_sort_sim.layout import TaskLayout, random_stack, session_schedule  # noqa: E402
from weight_sort_sim.planner import GRIPPER_OPEN_PICK, MotionConfig, Planner, WeighConfig  # noqa: E402


@pytest.fixture(scope="module")
def planner() -> Planner:
    return Planner(Kinematics("usd"), MotionConfig())


def test_layout_matches_task_description():
    lay = TaskLayout()
    assert lay.stack_xy[0] == pytest.approx(0.0646 + 0.25)
    np.testing.assert_allclose(lay.zone_xy("left"), lay.stack_xy + [0.055, 0.15])  # robot's left is +y
    np.testing.assert_allclose(lay.zone_xy("right"), lay.stack_xy + [0.055, -0.15])
    assert lay.side_for_mass(0.050) == "right"
    assert lay.side_for_mass(0.030) == "left"
    # Top box body centre: riser + 3 boxes + half a body above the table.
    assert lay.stack_grasp_point(4)[2] == pytest.approx(lay.table_z + 0.03 + 3 * 0.030 + 0.0095)


def test_schedule_stacks_two_per_side():
    lay = TaskLayout()
    for seed in range(10):
        trials = session_schedule(lay, random_stack(lay, np.random.default_rng(seed)))
        assert [t.n_left_in_stack for t in trials] == [4, 3, 2, 1]
        for side in ("left", "right"):
            assert [t.n_already_in_zone for t in trials if t.side == side] == [0, 1]


def test_urdf_fk_matches_reference_pose():
    """FK of the rest pose, computed once with pinocchio from the same URDF (2026-12-06)."""
    kin = Kinematics("urdf")
    tcp = kin.fk(np.deg2rad(REST_POSE_REAL[:5]))[:3, 3]
    np.testing.assert_allclose(tcp, [0.129221, 0.005366, -0.015852], atol=1e-6)


def test_usd_model_differs_only_slightly():
    q = np.deg2rad(np.array([10.0, -30.0, 60.0, -20.0, 90.0]))
    d = np.linalg.norm(Kinematics("urdf").fk(q)[:3, 3] - Kinematics("usd").fk(q)[:3, 3])
    assert 0.0 < d < 0.01


def test_unit_round_trip():
    real = np.array([-38.37, -1.8, 63.25, -44.35, 90.77, 30.0])
    np.testing.assert_allclose(sim_to_real(real_to_sim(real)), real, atol=1e-9)
    assert np.rad2deg(real_to_sim(np.r_[np.zeros(5), 0.0])[5]) == pytest.approx(-10.0)
    assert np.rad2deg(real_to_sim(np.r_[np.zeros(5), 100.0])[5]) == pytest.approx(100.0)


@pytest.mark.parametrize("n_left", [4, 3, 2, 1])
def test_pick_reaches_every_level(planner: Planner, n_left: int):
    lay = TaskLayout()
    grasp = lay.stack_grasp_point(n_left)
    motion = planner.pick(grasp)
    names = [s.name for s in motion.segments]
    assert names == [
        "start",
        "to_ready",
        "turn",
        "to_pregrasp",
        "open",
        "approach",
        "center",
        "close",
        "lift",
        "lifted",
    ]
    np.testing.assert_allclose(motion.targets[0], REST_POSE_SIM)
    approach_end = motion.segments[5].targets[-1]
    tcp = planner.kin.fk(np.deg2rad(approach_end[:5]))
    body_centre = tcp[:3, 3] + tcp[:3, :3] @ np.asarray(planner.cfg.grasp_offset_tcp)
    assert np.linalg.norm(body_centre - grasp) < 0.003
    assert tcp[2, 2] < 0.05  # approach axis level or pointing down
    assert approach_end[5] == GRIPPER_OPEN_PICK
    assert abs(approach_end[4] - planner.cfg.wrist_roll_deg) < 5


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("n_already", [0, 1])
def test_place_reaches_both_levels(planner: Planner, side: str, n_already: int):
    lay = TaskLayout()
    weigh = np.array([-38.37, -1.80, 63.25, -44.35, 90.77, 0.0])
    motion = planner.place(
        lay.zone_place_point(side, n_already), start=weigh, task=f"Place the object in the {side} bin"
    )
    np.testing.assert_allclose(motion.targets[0], weigh)
    np.testing.assert_allclose(motion.targets[-1], REST_POSE_SIM)
    assert [s.name for s in motion.segments] == [
        "start",
        "to_hover",
        "lower",
        "loosen",
        "down",
        "uncenter",
        "open",
        "retreat",
        "turn",
        "to_rest",
        "rest",
    ]


def test_weigh_matches_real_routine(planner: Planner):
    """E033 routine: 2 s still, 3 x (0.5 s hold, 1.5 s up, 0.5 s hold, 1.5 s down), 0.5 s hold = 435 frames;
    the top of a stroke is the TCP 10 cm straight up, moving only shoulder lift and elbow."""
    bottom = np.array([-38.37, -1.80, 63.25, -44.35, -90.0, 0.0])
    targets = planner.weigh(bottom, WeighConfig()).targets
    assert targets.shape == (435, 6)
    np.testing.assert_allclose(targets[0], bottom)
    np.testing.assert_allclose(targets[-1], bottom)
    top = planner.stroke_top(bottom, 0.10)
    np.testing.assert_allclose(top[[0, 3, 4, 5]], bottom[[0, 3, 4, 5]])
    rise = planner.kin.fk(np.deg2rad(top[:5]))[:3, 3] - planner.kin.fk(np.deg2rad(bottom[:5]))[:3, 3]
    np.testing.assert_allclose(rise, [0.0, 0.0, 0.10], atol=2e-4)
    assert np.isclose(np.abs(targets - top).sum(axis=1), 0).sum() == 3 * 16  # end of each up stroke + hold


def test_place_ends_at_next_ready_pose(planner: Planner):
    """Between boxes the arm goes from the place straight to the next pick's ready pose, and the next
    pick starts there without a move back toward the rest pose (user, 2026-12-07)."""
    lay = TaskLayout()
    weigh = np.array([-38.37, -1.80, 63.25, -44.35, 90.77, 0.0])
    ready = planner.ready_pose(lay.stack_grasp_point(3))
    place = planner.place(lay.zone_place_point("left", 0), start=weigh, task="", rest=ready)
    assert [s.name for s in place.segments][-2:] == ["to_ready", "ready"]
    np.testing.assert_allclose(place.targets[-1], ready)
    pick = planner.pick(lay.stack_grasp_point(3), start=place.targets[-1])
    assert [s.name for s in pick.segments][:3] == ["start", "to_pregrasp", "open"]


def test_motions_are_smooth(planner: Planner):
    motion = planner.pick(TaskLayout().stack_grasp_point(4))
    arm_step = np.abs(np.diff(motion.targets[:, :5], axis=0)).max()
    # deg per frame at 30 fps; the E033 teleoperated episodes peak at 1.7-5.0
    assert arm_step < 3.5


def test_box_usda_has_mass_and_two_cylinders():
    text = box_usda(TaskLayout().box, 0.05)
    assert "float physics:mass = 0.05" in text
    assert text.count('def Cylinder "') == 2


# E033 weighing pose with the wrist turned to the camera-up roll (to be re-measured on the robot).
WEIGH_POSE = np.array([-38.37, -1.80, 63.25, -44.35, MotionConfig.wrist_roll_deg, 0.0])


@pytest.mark.parametrize("order_g", sorted(set(itertools.permutations([30, 30, 50, 50]))))
def test_session_does_not_sweep_through_boxes(planner: Planner, order_g: tuple[int, ...]):
    """Held box and free TCP stay clear of the stack and the zones for every stack order.

    The retreat is checked before the just-released box is counted: it leaves the way it came in.
    """
    lay, kin = TaskLayout(), planner.kin
    offset = np.asarray(planner.cfg.held_offset_tcp)
    q = REST_POSE_SIM.copy()
    zones = {"left": 0, "right": 0}
    hits = []
    for t in session_schedule(lay, [m / 1000 for m in order_g]):
        n = t.n_left_in_stack
        pick = planner.pick(lay.stack_grasp_point(n), start=q)
        for s in pick.segments:
            if s.name in ("to_ready", "turn", "to_pregrasp", "open"):
                hits.append(
                    check_segment(kin, lay, s.name, s.targets, obstacles(lay, n, zones), holding=False)
                )
            if s.name in ("lift", "lifted"):
                hits.append(
                    check_segment(
                        kin,
                        lay,
                        s.name,
                        s.targets,
                        obstacles(lay, n - 1, zones),
                        holding=True,
                        offset_tcp=offset,
                    )
                )
        to_weigh = planner.program_move(pick.targets[-1], WEIGH_POSE)
        hits.append(
            check_segment(
                kin,
                lay,
                "weigh",
                to_weigh.targets,
                obstacles(lay, n - 1, zones),
                holding=True,
                offset_tcp=offset,
            )
        )
        # Ends at the next pick's ready pose, the last place at the rest pose.
        end = planner.ready_pose(lay.stack_grasp_point(n - 1)) if n > 1 else REST_POSE_SIM
        place = planner.place(
            lay.zone_place_point(t.side, t.n_already_in_zone),
            start=WEIGH_POSE,
            task="",
            clear_z=lay.clear_tcp_z(n - 1, zones),
            rest=end,
        )
        before = obstacles(lay, n - 1, zones)
        zones[t.side] += 1
        after = obstacles(lay, n - 1, zones)
        for s in place.segments:
            if s.name in ("rise", "to_hover"):
                hits.append(
                    check_segment(kin, lay, s.name, s.targets, before, holding=True, offset_tcp=offset)
                )
            if s.name == "retreat":
                hits.append(check_segment(kin, lay, s.name, s.targets, before, holding=False))
            if s.name in ("clear", "turn", "to_rest", "to_ready"):
                hits.append(check_segment(kin, lay, s.name, s.targets, after, holding=False))
        q = place.targets[-1].copy()
    np.testing.assert_allclose(q, REST_POSE_SIM)
    hits = [h for h in hits if h is not None]
    assert not hits, [(h.segment, round(h.depth_m, 3)) for h in hits]


def test_recorder_end_pose_check_matches_the_sim():
    """lerobot-record --weight_sort refuses to end a place until the arm is where the sim's place
    ends (EndPoseCheck): its constants must be the sim's, and the sim's ready poses must pass."""
    episode = pytest.importorskip("lerobot.robots.so_follower.weight_sort_episode")
    lay = TaskLayout()
    kin = Kinematics("urdf")
    check = episode.EndPoseCheck(tcp_position=lambda q: kin.fk(np.deg2rad(np.asarray(q)[:5]))[:3, 3])
    np.testing.assert_allclose(check.stack_xy_m, lay.stack_xy)
    np.testing.assert_allclose(check.rest_pose, REST_POSE_REAL)
    planner = Planner(Kinematics("usd"), MotionConfig())
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    for n_left in (1, 2, 3):  # the next box, after a place of box 1..3 of the stack
        q_real = planner.ready_pose(lay.stack_grasp_point(n_left))  # deg, gripper 0-100
        obs = {f"{m}.pos": float(v) for m, v in zip(names, q_real, strict=True)}
        obs["gripper.current_raw"] = 0.0
        assert check.blocker(obs, last_box=False) is None, (n_left, check.blocker(obs, last_box=False))
        assert check.blocker(obs, last_box=True) is not None  # the last box must go to rest
    rest = {f"{m}.pos": float(v) for m, v in zip(names, REST_POSE_REAL, strict=True)}
    rest["gripper.current_raw"] = 0.0
    assert check.blocker(rest, last_box=True) is None
    assert check.blocker(rest, last_box=False) is not None  # too low and away from the stack
