"""Tests for the weight-sorting helpers: leader alignment, grasp detection, bin choice, references.

No hardware: the robot and the leader arm are fakes.
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from lerobot.robots.so_follower.leader_alignment import (
    SO_MOTORS,
    alignment_status,
    load_pose_file,
    move_joints_linear,
    wait_for_leader_alignment,
)
from lerobot.rollout.strategies.weight_sort import GraspDetector, WeightSortStrategyConfig, choose_bin

POSE = {"shoulder_pan": 0.0, "shoulder_lift": -20.0, "elbow_flex": 30.0, "wrist_flex": 60.0,
        "wrist_roll": 0.0, "gripper": 30.0}


def _pos(values: dict[str, float]) -> dict[str, float]:
    return {f"{m}.pos": float(values[m]) for m in SO_MOTORS}


class _FakeRobot:
    def __init__(self, q: dict[str, float]):
        self.q = dict(q)
        self.sent: list[dict[str, float]] = []

    def get_observation(self):
        return dict(self.q)

    def send_action(self, action):
        self.q.update(action)
        self.sent.append(dict(action))
        return action


class _ConvergingLeader:
    """A leader that moves a fixed fraction of the way to the follower on every read."""

    def __init__(self, start: dict[str, float], robot: _FakeRobot, rate: float = 0.5):
        self.q = dict(start)
        self.robot = robot
        self.rate = rate

    def get_action(self):
        target = self.robot.get_observation()
        self.q = {k: v + self.rate * (target[k] - v) for k, v in self.q.items()}
        return dict(self.q)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("lerobot.utils.robot_utils.precise_sleep", lambda s: None)


def test_load_pose_file_checks_robot_id(tmp_path):
    path = tmp_path / "pose.json"
    path.write_text(json.dumps({"robot_id": "orange_robot", "joints_deg": POSE}))
    assert load_pose_file(path, robot_id="orange_robot") == _pos(POSE)
    with pytest.raises(ValueError):
        load_pose_file(path, robot_id="other_robot")


def test_move_joints_linear_reaches_target_at_bounded_speed():
    robot = _FakeRobot(_pos(POSE))
    target = _pos({**POSE, "shoulder_lift": 10.0, "gripper": 0.0})  # 30 deg and 30 gripper units
    calls = []
    move_joints_linear(robot, target, speed_per_s=20.0, fps=30.0, on_step=lambda: calls.append(1))
    assert robot.get_observation() == pytest.approx(target)
    assert len(robot.sent) == len(calls) == 45  # 30 / 20 * 30
    lift = [a["shoulder_lift.pos"] for a in robot.sent]
    assert np.max(np.abs(np.diff(lift))) <= 20.0 / 30.0 + 1e-9


def test_move_from_goal_keeps_grip_and_does_not_sag():
    """Loaded arm: measured pose sags below the goal and the gripper is blocked open by the object."""
    goal = _pos({**POSE, "gripper": 20.0})
    robot = _FakeRobot(_pos({**POSE, "shoulder_lift": -18.0, "gripper": 30.0}))  # measured
    target = _pos({**POSE, "elbow_flex": 40.0, "gripper": 0.0})
    move_joints_linear(robot, target, speed_per_s=20.0, fps=30.0, start=goal, immediate=["gripper.pos"])
    first = robot.sent[0]
    assert first["gripper.pos"] == 0.0  # closes harder at once, never looser than the goal (20)
    assert first["shoulder_lift.pos"] == pytest.approx(-20.0)  # continues from the goal, not the sagged -18
    assert all(a["gripper.pos"] == 0.0 for a in robot.sent)
    assert len(robot.sent) == 15  # 10 deg of elbow at 20 deg/s, 30 fps; the gripper does not set the duration


def test_read_goal_positions_unwraps_and_reads_goal_register():
    from types import SimpleNamespace

    from lerobot.robots.so_follower.leader_alignment import read_goal_positions

    reads = []

    class _Bus:
        def sync_read(self, register, num_retry=0):
            reads.append((register, num_retry))
            return dict(POSE)

    inner = SimpleNamespace(bus=_Bus(), config=SimpleNamespace(num_read_retries=3))
    assert read_goal_positions(SimpleNamespace(inner=inner)) == _pos(POSE)
    assert reads == [("Goal_Position", 3)]


def test_alignment_gripper_is_one_sided():
    follower = _pos(POSE)
    more_closed = _pos({**POSE, "gripper": 0.0})
    more_open = _pos({**POSE, "gripper": 40.0})
    assert alignment_status(more_closed, follower, tol_deg=3.0, gripper_tol=2.0).aligned
    status = alignment_status(more_open, follower, tol_deg=3.0, gripper_tol=2.0)
    assert not status.aligned and not status.gripper_ok
    off = alignment_status(_pos({**POSE, "elbow_flex": 35.0}), follower, tol_deg=3.0, gripper_tol=2.0)
    assert not off.aligned and off.worst_joint == "elbow_flex" and off.worst_error == pytest.approx(5.0)


def test_wait_for_leader_alignment_returns_once_aligned():
    robot = _FakeRobot(_pos(POSE))
    leader = _ConvergingLeader(_pos({**POSE, "shoulder_lift": 10.0, "gripper": 0.0}), robot)
    assert wait_for_leader_alignment(robot, leader, tol_deg=3.0, hold_s=0.0, report=lambda s: None)
    assert robot.sent == []  # the follower is never commanded while waiting


def test_wait_for_leader_alignment_can_abort():
    robot = _FakeRobot(_pos(POSE))
    leader = _ConvergingLeader(_pos({**POSE, "shoulder_lift": 90.0}), robot, rate=0.0)
    assert not wait_for_leader_alignment(robot, leader, should_abort=lambda: True, report=lambda s: None)


def test_grasp_detector_needs_squeeze_lift_and_time():
    det = GraspDetector(min_current=10.0, hold_s=0.5, lift_min_m=0.03)
    det.reset(tcp_z0=0.10)
    assert not det.update(0.0, 20.0, 0.11)  # squeezing but not lifted
    assert not det.update(0.1, 20.0, 0.14)  # lifted, timer starts
    assert not det.update(0.4, 20.0, 0.14)
    assert not det.update(0.5, 5.0, 0.14)  # squeeze lost: timer restarts
    assert not det.update(0.6, 20.0, 0.14)
    assert det.update(1.1, 20.0, 0.14)
    with pytest.raises(RuntimeError):
        GraspDetector(10.0, 0.5, 0.03).update(0.0, 20.0, 0.2)


def test_choose_bin():
    assert choose_bin("HEAVIER", 3.0, "left") == ("left", "HEAVIER")
    assert choose_bin("LIGHTER", -3.0, "left") == ("right", "LIGHTER")
    assert choose_bin("UNSURE", 0.4, "left") == ("left", "HEAVIER")
    assert choose_bin("UNSURE", -0.4, "right") == ("left", "LIGHTER")


def test_strategy_config_validation():
    with pytest.raises(ValueError):
        WeightSortStrategyConfig().validate()
    with pytest.raises(ValueError):
        WeightSortStrategyConfig(weigh_session_dir="x", heavy_bin="middle").validate()
    WeightSortStrategyConfig(weigh_session_dir="x").validate()


def test_load_weigh_reference(tmp_path):
    from lerobot.robots.so_follower.dynamics.weigh_routine import load_weigh_reference

    rows = [
        {"run_id": "r0_empty", "label": "empty", "delta_fz_slef_up": ""},
        {"run_id": "r1_baseline", "label": "baseline", "delta_fz_slef_up": "3.1"},
        {"run_id": "r2_baseline", "label": "baseline", "delta_fz_slef_up": "3.3"},
        {"run_id": "r3_item", "label": "m200", "delta_fz_slef_up": "5.0"},
    ]
    with open(tmp_path / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "r2_baseline").mkdir()
    (tmp_path / "r2_baseline" / "config.json").write_text(json.dumps({
        "args": {"pose_file": "weigh_pose.json"},
        "routine": {"stroke_height_m": 0.06, "n_strokes": 4, "unknown_key": 1},
    }))
    ref = load_weigh_reference(tmp_path)
    assert ref.baseline_deltas == [3.1, 3.3]
    assert ref.routine.stroke_height_m == 0.06 and ref.routine.n_strokes == 4
    assert ref.pose_file == "weigh_pose.json" and ref.feature_key == "delta_fz_slef_up"

    rows = [r for r in rows if r["run_id"] != "r2_baseline"]
    with open(tmp_path / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        load_weigh_reference(tmp_path)


class _FakeEngine:
    def __init__(self):
        self.task = ""
        self.log: list[str] = []

    def set_task(self, task):
        self.task = task
        self.log.append(f"set_task:{task}")
        return True

    def resume(self):
        self.log.append("resume")

    def pause(self):
        self.log.append("pause")

    def reset(self):
        self.log.append("reset")

    def notify_observation(self, obs):
        pass


class _FakeInterpolator:
    multiplier = 1

    def needs_new_action(self):
        return True

    def reset(self):
        pass


class _ArmWithGripperCurrent(_FakeRobot):
    """Gripper current reads high while the gripper is closed on an object (pos < 35)."""

    supports_hold = False
    hardware_failure = None

    def get_observation(self):
        obs = dict(self.q)
        obs["gripper.current_raw"] = 20.0 if self.q["gripper.pos"] < 35 else 2.0
        return obs


def test_weight_sort_trial_switches_policy_and_program(monkeypatch, tmp_path):
    """One trial with fakes: empty reference, pick until grasp+lift, weigh, place in the heavy bin."""
    from threading import Event
    from types import SimpleNamespace

    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighReference, WeighRoutineConfig

    robot = _ArmWithGripperCurrent(_pos({**POSE, "gripper": 60.0}))
    engine = _FakeEngine()

    def fake_policy_step(obs_processed, obs_raw, ctx, interpolator, timer=None):
        # "Pick": close the gripper and lift (shoulder_lift decreasing raises the TCP here).
        # "Place": open the gripper.
        if engine.task.startswith("Pick"):
            robot.send_action({"gripper.pos": 20.0, "shoulder_lift.pos": robot.q["shoulder_lift.pos"] - 1.0})
        else:
            robot.send_action({"gripper.pos": 60.0})

    monkeypatch.setattr(ws, "send_next_action", fake_policy_step)
    answers = iter(["", "200", "q"])  # empty reference, trial 0 (200 g), quit
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))

    cfg = ws.WeightSortStrategyConfig(weigh_session_dir="unused", output_dir=str(tmp_path), heavy_bin="left",
                                      pick_timeout_s=10.0, place_duration_s=0.05, grasp_hold_s=0.0)
    strategy = ws.WeightSortStrategy(cfg)
    strategy._engine, strategy._interpolator = engine, _FakeInterpolator()
    strategy._reference = WeighReference([3.1, 3.3, 3.2], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up", "s")
    strategy._pin_ctx = build_pinocchio_context("so101_follower")
    strategy._grasp = ws.GraspDetector(cfg.holding_min_gripper_current, cfg.grasp_hold_s, cfg.lift_min_m)
    strategy._empty_means, strategy._empty_ref_trial = None, -1
    strategy._out = tmp_path
    readings = iter([{"fz_slef_up": 0.0}, {"fz_slef_up": 5.0}])  # empty, then the held object
    monkeypatch.setattr(strategy, "_weigh_once", lambda: next(readings))
    homes = []
    monkeypatch.setattr(strategy, "return_to_initial_position", lambda hw: homes.append(1) or True)

    ctx = SimpleNamespace(
        runtime=SimpleNamespace(shutdown_event=Event(), cadence_report=None,
                                cfg=SimpleNamespace(fps=1000, use_torch_compile=False)),
        hardware=SimpleNamespace(robot_wrapper=robot),
        processors=SimpleNamespace(robot_observation_processor=lambda obs: obs),
    )
    strategy.run(ctx)

    with open(tmp_path / "trials.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    assert row["pick_ok"] == "1" and row["verdict"] == "HEAVIER" and row["bin"] == "left"
    assert row["true_mass_g"] == "200.0" and row["place_task"] == cfg.place_left_task
    # Each policy phase: drop queued actions, set the instruction, then resume; pause when it ends.
    tasks = [e for e in engine.log if e.startswith("set_task")]
    assert tasks == [f"set_task:{cfg.pick_task}", f"set_task:{cfg.place_left_task}"]
    for task in (cfg.pick_task, cfg.place_left_task):
        i = engine.log.index(f"set_task:{task}")
        assert engine.log[i - 1] == "reset" and engine.log[i + 1] == "resume" and "pause" in engine.log[i + 2:]
    assert len(homes) == 2  # after the empty reference and after the trial
