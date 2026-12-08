"""Tests for the weight-sorting helpers: leader alignment, grasp detection, bin choice, references.

No hardware: the robot and the leader arm are fakes.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from lerobot.robots.so_follower.leader_alignment import (
    SO_MOTORS,
    alignment_status,
    load_pose_file,
    move_joints_linear,
    wait_for_leader_alignment,
)
from lerobot.robots.so_follower.weight_sort_episode import GraspDetector
from lerobot.rollout.strategies.weight_sort import WeightSortStrategyConfig, choose_bin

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
    det = GraspDetector(min_current=10.0, hold_s=0.5, lift_min_m=0.08)
    det.reset()
    assert not det.update(0.0, 5.0, 0.30)  # not squeezing: the height before the grasp does not count
    assert not det.update(0.1, 20.0, 0.10)  # squeeze starts at 0.10 m: lift measured from here
    assert not det.update(0.2, 20.0, 0.17)  # 7 cm: not yet
    assert not det.update(0.3, 20.0, 0.18)  # 8 cm: timer starts
    assert not det.update(0.6, 20.0, 0.18)
    assert not det.update(0.7, 5.0, 0.18)  # squeeze lost: new grasp reference next time
    assert not det.update(0.8, 20.0, 0.18)  # new reference 0.18 m
    assert not det.update(1.5, 20.0, 0.25)
    assert not det.update(1.6, 20.0, 0.26)  # 8 cm above the new reference: timer starts
    assert det.update(2.1, 20.0, 0.26)
    with pytest.raises(RuntimeError):
        GraspDetector(10.0, 0.5, 0.08).update(0.0, 20.0, 0.2)


def test_grasp_detector_status_says_what_is_missing():
    det = GraspDetector(min_current=10.0, hold_s=0.5, lift_min_m=0.08)
    det.reset()
    assert "waiting" in det.status()
    det.update(0.0, 6.2, 0.10)
    s = det.status()
    assert "6.2" in s and "close the leader gripper more" in s and "lift since grasp" not in s
    det.update(0.1, 20.0, 0.10)  # squeeze starts here
    det.update(0.2, 20.0, 0.131)
    s = det.status()
    assert "20.0" in s and "3.1 cm" in s and "need 8.0" in s and "lift higher" in s
    det.update(0.3, 20.0, 0.19)
    det.update(0.5, 20.0, 0.19)
    s = det.status()
    assert "holding 0.2/0.5 s" in s and "keep still" in s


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


def test_load_weigh_reference_with_heavy_reference(tmp_path):
    from lerobot.robots.so_follower.dynamics.weigh_routine import load_weigh_reference

    def write(rows):
        with open(tmp_path / "summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    rows = [
        {"run_id": "r0_empty", "label": "empty", "delta_fz_slef_up": ""},
        {"run_id": "r1_baseline", "label": "baseline", "delta_fz_slef_up": "1.0"},
        {"run_id": "r2_heavy_ref", "label": "heavy_ref", "delta_fz_slef_up": "2.0"},
        {"run_id": "r3_baseline", "label": "baseline", "delta_fz_slef_up": "1.1"},
        {"run_id": "r4_heavy_ref", "label": "heavy_ref", "delta_fz_slef_up": "2.2"},
    ]
    write(rows)
    (tmp_path / "r3_baseline").mkdir()
    (tmp_path / "r3_baseline" / "config.json").write_text(json.dumps({
        "args": {"pose_file": "weigh_pose.json"}, "routine": {"n_strokes": 4}}))
    ref = load_weigh_reference(tmp_path)
    assert ref.baseline_deltas == [1.0, 1.1] and ref.heavy_deltas == [2.0, 2.2]
    assert ref.two_references

    write([r for r in rows if r["run_id"] != "r4_heavy_ref"])  # a single heavy run is an error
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
    monkeypatch.setattr(
        strategy, "_weigh_once", lambda keep_grip=False: SimpleNamespace(means=next(readings), strokes=[])
    )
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


# ---------------------------------------------------------------------- replay fallbacks (A / B)

NAMES = [f"{m}.pos" for m in SO_MOTORS]


def _clip(n: int, task: str, **offsets: float):
    from lerobot.robots.so_follower.trajectory_replay import ReplayClip

    frames = [{k: v + i * offsets.get(k.removesuffix(".pos"), 0.0) for k, v in _pos(POSE).items()} for i in range(n)]
    return ReplayClip(frames, 30.0, task, f"test {task}")


def test_clip_from_array_reorders_columns_and_checks_names():
    from lerobot.robots.so_follower.trajectory_replay import clip_from_array

    names = list(reversed(NAMES)) + ["extra"]
    row = [float(POSE[n.removesuffix(".pos")]) for n in reversed(NAMES)] + [99.0]
    clip = clip_from_array(np.array([row, row]), names, 30, "Pick up the object", "src")
    assert clip.actions[0] == _pos(POSE) and clip.duration_s == pytest.approx(2 / 30)
    with pytest.raises(ValueError):
        clip_from_array(np.array([row]), names[1:], 30, "t", "src")


def test_play_clip_approaches_then_streams_and_can_stop():
    from lerobot.robots.so_follower.trajectory_replay import play_clip

    clip = _clip(5, "t", elbow_flex=1.0)
    robot = _FakeRobot(_pos({**POSE, "elbow_flex": 20.0}))  # 10 deg from the first frame
    assert play_clip(robot, clip, approach_speed_deg_s=20.0) == 5
    assert len(robot.sent) == 15 + 5  # approach (10 deg at 20 deg/s, 30 fps) + frames
    assert robot.sent[-5:] == clip.actions
    calls = iter([False, False, True])
    assert play_clip(_FakeRobot(_pos(POSE)), clip, should_stop=lambda: next(calls)) == 2


def test_replay_config_validation():
    ok = {"weigh_session_dir": "x", "pick_source": "replay", "place_source": "replay", "replay_repo_id": "u/d",
          "pick_episode": 0, "place_left_episode": 50, "place_right_episode": 75}
    cfg = WeightSortStrategyConfig(**ok)
    cfg.validate()
    assert not cfg.uses_policy
    assert cfg.replay_episodes() == {"pick": 0, "place_left": 50, "place_right": 75}
    with pytest.raises(ValueError):
        WeightSortStrategyConfig(**{**ok, "place_right_episode": -1}).validate()
    with pytest.raises(ValueError):
        WeightSortStrategyConfig(**{**ok, "replay_repo_id": ""}).validate()
    with pytest.raises(ValueError):
        WeightSortStrategyConfig(**{**ok, "pick_source": "act"}).validate()
    b = WeightSortStrategyConfig(weigh_session_dir="x", place_source="replay", replay_repo_id="u/d",
                                 place_left_episode=50, place_right_episode=75)
    b.validate()
    assert b.uses_policy and set(b.replay_episodes()) == {"place_left", "place_right"}


def test_scripted_sort_cli_replays_both_phases_with_strategy_flags():
    """Regression: any --strategy.* flag made draccus rebuild the strategy from the class defaults
    (pick/place source = policy), so the replay-only script refused to start."""
    import importlib.util

    import draccus

    path = Path(__file__).parents[3] / "scripts" / "hpi_sort_by_weight_scripted.py"
    spec = importlib.util.spec_from_file_location("hpi_sort_by_weight_scripted", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    args = ["--robot.type=so101_follower", "--robot.port=/dev/null", "--robot.id=orange_robot",
            "--strategy.weigh_session_dir=s", "--strategy.heavy_bin=right", "--strategy.replay_repo_id=u/d",
            "--strategy.pick_episode=0", "--strategy.place_left_episode=2", "--strategy.place_right_episode=3"]
    cfg = draccus.parse(module.ScriptedSortConfig, args=args)
    assert cfg.strategy.uses_policy  # what draccus hands over
    strategy = module.replay_only(cfg.strategy)
    assert not strategy.uses_policy
    strategy.validate()
    assert strategy.replay_episodes() == {"pick": 0, "place_left": 2, "place_right": 3}
    assert strategy.heavy_bin == "right"

    # A stack of boxes: one pick clip per level, given as a list on the command line.
    stack = [a for a in args if not a.startswith("--strategy.pick_episode=")] + ["--strategy.pick_episodes=[0,4,5,6]"]
    strategy = module.replay_only(draccus.parse(module.ScriptedSortConfig, args=stack).strategy)
    strategy.validate()
    assert strategy.pick_episodes == [0, 4, 5, 6]
    assert strategy.replay_episodes() == {"pick_0": 0, "pick_1": 4, "pick_2": 5, "pick_3": 6,
                                          "place_left": 2, "place_right": 3}
    assert [strategy.pick_clip_name(t) for t in range(4)] == ["pick_0", "pick_1", "pick_2", "pick_3"]


def test_pick_episodes_config_validation():
    ok = {"weigh_session_dir": "x", "pick_source": "replay", "place_source": "replay", "replay_repo_id": "u/d",
          "place_left_episode": 2, "place_right_episode": 3, "pick_episodes": [0, 4]}
    WeightSortStrategyConfig(**ok).validate()
    with pytest.raises(ValueError, match="not both"):
        WeightSortStrategyConfig(**{**ok, "pick_episode": 0}).validate()
    with pytest.raises(ValueError, match=">= 0"):
        WeightSortStrategyConfig(**{**ok, "pick_episodes": [0, -1]}).validate()
    with pytest.raises(ValueError, match="pick_source=replay"):
        WeightSortStrategyConfig(**{**ok, "pick_source": "policy"}).validate()
    assert WeightSortStrategyConfig(**{**ok, "pick_episodes": []}).pick_clip_name(3) == "pick"


def test_weight_sort_trial_without_policy(monkeypatch, tmp_path):
    """Fallback A: replayed pick (closes and lifts), weigh, replayed place into the light bin."""
    from threading import Event
    from types import SimpleNamespace

    import lerobot.robots.so_follower.leader_alignment as la
    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighReference, WeighRoutineConfig

    robot = _ArmWithGripperCurrent(_pos({**POSE, "gripper": 60.0}))
    goals = []
    monkeypatch.setattr(la, "read_goal_positions", lambda r: goals.append(1) or dict(r.q))
    answers = iter(["", "80", "q"])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))

    cfg = ws.WeightSortStrategyConfig(weigh_session_dir="unused", output_dir=str(tmp_path), heavy_bin="left",
                                      pick_source="replay", place_source="replay", replay_repo_id="u/d",
                                      pick_episode=0, place_left_episode=1, place_right_episode=2)
    strategy = ws.WeightSortStrategy(cfg)
    pick = _clip(30, cfg.pick_task, shoulder_lift=-1.0, gripper=-1.0)  # lift and close to gripper 1
    place_right = _clip(3, cfg.place_right_task, gripper=10.0)
    strategy._clips = {"pick": pick, "place_left": _clip(3, cfg.place_left_task), "place_right": place_right}
    strategy._reference = WeighReference([3.1, 3.3, 3.2], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up", "s")
    strategy._pin_ctx = build_pinocchio_context("so101_follower")
    strategy._empty_means, strategy._empty_ref_trial = None, -1
    strategy._out = tmp_path
    readings = iter([{"fz_slef_up": 0.0}, {"fz_slef_up": 1.0}])  # empty, then a light object
    monkeypatch.setattr(
        strategy, "_weigh_once", lambda keep_grip=False: SimpleNamespace(means=next(readings), strokes=[])
    )
    monkeypatch.setattr(strategy, "return_to_initial_position", lambda hw: True)

    ctx = SimpleNamespace(runtime=SimpleNamespace(shutdown_event=Event()),
                          hardware=SimpleNamespace(robot_wrapper=robot))
    strategy.run(ctx)  # no engine, no interpolator, no timer

    with open(tmp_path / "trials.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["pick_ok"] == "1" and row["verdict"] == "LIGHTER" and row["bin"] == "right"
    assert robot.sent[-3:] == place_right.actions
    assert len(goals) == 2  # pick and place both start from the servo goals


def test_weight_sort_two_references_weighs_once_and_never_unsure(monkeypatch, tmp_path):
    """30 g / 50 g case: the light item reads at the light mean. One baseline would call that UNSURE
    and re-weigh; two references sort it LIGHTER on the first weighing (heavy bin = right -> left)."""
    from threading import Event
    from types import SimpleNamespace

    import lerobot.robots.so_follower.leader_alignment as la
    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighReference, WeighRoutineConfig

    robot = _ArmWithGripperCurrent(_pos({**POSE, "gripper": 60.0}))
    monkeypatch.setattr(la, "read_goal_positions", lambda r: dict(r.q))
    answers = iter(["", "30", "q"])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))

    cfg = ws.WeightSortStrategyConfig(weigh_session_dir="unused", output_dir=str(tmp_path), heavy_bin="right",
                                      pick_source="replay", place_source="replay", replay_repo_id="u/d",
                                      pick_episode=0, place_left_episode=2, place_right_episode=3)
    strategy = ws.WeightSortStrategy(cfg)
    pick = _clip(30, cfg.pick_task, shoulder_lift=-1.0, gripper=-1.0)
    place_left = _clip(3, cfg.place_left_task, gripper=10.0)
    strategy._clips = {"pick": pick, "place_left": place_left, "place_right": _clip(3, cfg.place_right_task)}
    strategy._reference = WeighReference([0.9, 1.0, 1.1], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up",
                                         "s", heavy_deltas=[1.9, 2.0, 2.1])
    strategy._pin_ctx = build_pinocchio_context("so101_follower")
    strategy._empty_means, strategy._empty_ref_trial = None, -1
    strategy._out = tmp_path
    # empty, then exactly the light mean; a second weighing would exhaust the iterator
    readings = iter([{"fz_slef_up": 0.0}, {"fz_slef_up": 1.0}])
    monkeypatch.setattr(
        strategy, "_weigh_once", lambda keep_grip=False: SimpleNamespace(means=next(readings), strokes=[])
    )
    monkeypatch.setattr(strategy, "return_to_initial_position", lambda hw: True)

    ctx = SimpleNamespace(runtime=SimpleNamespace(shutdown_event=Event()),
                          hardware=SimpleNamespace(robot_wrapper=robot))
    strategy.run(ctx)

    with open(tmp_path / "trials.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["verdict"] == "LIGHTER" and row["decided"] == "LIGHTER" and row["bin"] == "left"
    assert robot.sent[-3:] == place_left.actions


def test_weight_sort_stack_replays_one_pick_clip_per_level_then_stops(monkeypatch, tmp_path):
    """Stack of 3 boxes: trial i replays pick clip i (top to bottom), each box is weighed and placed,
    and the run ends after the last pick clip without a 'q'."""
    from threading import Event
    from types import SimpleNamespace

    import lerobot.robots.so_follower.leader_alignment as la
    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighReference, WeighRoutineConfig
    from lerobot.robots.so_follower.trajectory_replay import ReplayClip

    robot = _ArmWithGripperCurrent(_pos({**POSE, "gripper": 60.0}))
    monkeypatch.setattr(la, "read_goal_positions", lambda r: dict(r.q))
    answers = iter(["", "30", "50", "30"])  # empty reference, then one prompt per trial; no "q"
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))

    cfg = ws.WeightSortStrategyConfig(weigh_session_dir="unused", output_dir=str(tmp_path), heavy_bin="right",
                                      pick_source="replay", place_source="replay", replay_repo_id="u/d",
                                      pick_episodes=[0, 4, 5], place_left_episode=2, place_right_episode=3)
    cfg.validate()
    strategy = ws.WeightSortStrategy(cfg)
    lift = _clip(30, cfg.pick_task, shoulder_lift=-1.0, gripper=-1.0)
    strategy._clips = {f"pick_{i}": ReplayClip(lift.actions, 30.0, cfg.pick_task, f"level {i}") for i in range(3)}
    strategy._clips.update(place_left=_clip(3, cfg.place_left_task, gripper=10.0),
                           place_right=_clip(3, cfg.place_right_task, gripper=10.0))
    strategy._reference = WeighReference([0.9, 1.0, 1.1], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up",
                                         "s", heavy_deltas=[1.9, 2.0, 2.1])
    strategy._pin_ctx = build_pinocchio_context("so101_follower")
    strategy._empty_means, strategy._empty_ref_trial = None, -1
    strategy._out = tmp_path
    readings = iter([{"fz_slef_up": v} for v in (0.0, 1.0, 2.0, 1.0)])  # empty, light, heavy, light
    monkeypatch.setattr(
        strategy, "_weigh_once", lambda keep_grip=False: SimpleNamespace(means=next(readings), strokes=[])
    )
    monkeypatch.setattr(strategy, "return_to_initial_position", lambda hw: True)
    played = []
    original_play = strategy._play
    monkeypatch.setattr(strategy, "_play", lambda ctx, name: played.append(name) or original_play(ctx, name))

    ctx = SimpleNamespace(runtime=SimpleNamespace(shutdown_event=Event()),
                          hardware=SimpleNamespace(robot_wrapper=robot))
    strategy.run(ctx)

    assert played == ["pick_0", "place_left", "pick_1", "place_right", "pick_2", "place_left"]
    with open(tmp_path / "trials.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["pick_clip"] for r in rows] == ["level 0", "level 1", "level 2"]
    assert [r["bin"] for r in rows] == ["left", "right", "left"]
    assert all(r["pick_ok"] == "1" for r in rows)


def _run_replay_stack(monkeypatch, tmp_path, readings, allow_input=True, robot_cls=None, **cfg_kwargs):
    """Replay-only weight sort over len(readings) - 1 boxes (first reading = empty reference).

    ``allow_input=False`` fails on any keyboard prompt. Returns (clips played, trials.csv rows)."""
    from threading import Event
    from types import SimpleNamespace

    import lerobot.robots.so_follower.leader_alignment as la
    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighReference, WeighRoutineConfig
    from lerobot.robots.so_follower.trajectory_replay import ReplayClip

    robot = (robot_cls or _ArmWithGripperCurrent)(_pos({**POSE, "gripper": 60.0}))
    monkeypatch.setattr(la, "read_goal_positions", lambda r: dict(r.q))
    answers = iter([""] * 20)

    def fake_input(*args):
        if not allow_input:
            raise AssertionError(f"unexpected prompt: {args}")
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)

    cfg = ws.WeightSortStrategyConfig(weigh_session_dir="unused", output_dir=str(tmp_path), heavy_bin="right",
                                      pick_source="replay", place_source="replay", replay_repo_id="u/d",
                                      **cfg_kwargs)
    cfg.validate()
    strategy = ws.WeightSortStrategy(cfg)
    lift = _clip(30, cfg.pick_task, shoulder_lift=-1.0, gripper=-1.0)
    strategy._clips = {name: ReplayClip(lift.actions, 30.0, cfg.pick_task, f"src {name}")
                       for name in cfg.replay_episodes() if name.startswith("pick")}
    for name in cfg.replay_episodes():
        if name.startswith("place"):
            task = cfg.place_left_task if name.startswith("place_left") else cfg.place_right_task
            strategy._clips[name] = ReplayClip(_clip(3, task, gripper=10.0).actions, 30.0, task, f"src {name}")
    strategy._reference = WeighReference([0.9, 1.0, 1.1], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up",
                                         "s", heavy_deltas=[1.9, 2.0, 2.1])
    strategy._pin_ctx = build_pinocchio_context("so101_follower")
    strategy._empty_means, strategy._empty_ref_trial = None, -1
    strategy._out = tmp_path
    it = iter([{"fz_slef_up": v} for v in readings])
    monkeypatch.setattr(strategy, "_weigh_once", lambda keep_grip=False: SimpleNamespace(means=next(it), strokes=[]))
    monkeypatch.setattr(strategy, "return_to_initial_position", lambda hw: True)
    played = []
    original_play = strategy._play
    monkeypatch.setattr(strategy, "_play", lambda ctx, name: played.append(name) or original_play(ctx, name))

    strategy.run(SimpleNamespace(runtime=SimpleNamespace(shutdown_event=Event()),
                                 hardware=SimpleNamespace(robot_wrapper=robot)))
    with open(tmp_path / "trials.csv", newline="") as f:
        return played, list(csv.DictReader(f))


def test_weight_sort_places_stack_up_per_bin(monkeypatch, tmp_path):
    """Plan B: 4 pick clips (stack levels) and per-bin place clips L1, L2 / R1, R2. The n-th box
    sorted into a bin replays that bin's n-th place clip."""
    played, rows = _run_replay_stack(
        monkeypatch, tmp_path, readings=(0.0, 1.0, 2.0, 2.0, 1.0),  # empty, light, heavy, heavy, light
        pick_episodes=[0, 1, 2, 3], place_left_episodes=[4, 5], place_right_episodes=[6, 7],
    )
    assert played == ["pick_0", "place_left_0", "pick_1", "place_right_0",
                      "pick_2", "place_right_1", "pick_3", "place_left_1"]
    assert [r["bin"] for r in rows] == ["left", "right", "right", "left"]
    assert [r["place_clip"] for r in rows] == ["src place_left_0", "src place_right_0",
                                               "src place_right_1", "src place_left_1"]


def test_weight_sort_stops_when_a_bin_has_no_place_clip_left(monkeypatch, tmp_path):
    """A third light box (e.g. a misclassification) has no place clip in the left list: the run
    stops before placing instead of replaying a clip that would hit the boxes already there."""
    played, rows = _run_replay_stack(
        monkeypatch, tmp_path, readings=(0.0, 1.0, 1.0, 1.0),
        pick_episodes=[0, 1, 2], place_left_episodes=[4, 5], place_right_episodes=[6, 7],
    )
    assert played == ["pick_0", "place_left_0", "pick_1", "place_left_1", "pick_2"]
    assert [r["place_clip"] for r in rows] == ["src place_left_0", "src place_left_1", "bin full"]


def test_weight_sort_auto_runs_the_whole_stack_without_prompts(monkeypatch, tmp_path):
    played, rows = _run_replay_stack(
        monkeypatch, tmp_path, readings=(0.0, 1.0, 2.0, 2.0, 1.0), allow_input=False,
        auto=True, true_masses_g=[30, 50, 50, 30],
        pick_episodes=[0, 1, 2, 3], place_left_episodes=[4, 5], place_right_episodes=[6, 7],
    )
    assert len(played) == 8 and len(rows) == 4
    assert [r["true_mass_g"] for r in rows] == ["30.0", "50.0", "50.0", "30.0"]
    assert [r["bin"] for r in rows] == ["left", "right", "right", "left"]
    # every weighing (1 empty + 4 objects) is kept for diagnosis
    with open(tmp_path / "weighings.csv", newline="") as f:
        weighings = list(csv.DictReader(f))
    assert [(w["trial"], w["kind"]) for w in weighings] == [
        ("0", "empty"), ("0", "object"), ("1", "object"), ("2", "object"), ("3", "object")]
    assert [float(w["fz_slef_up"]) for w in weighings] == [0.0, 1.0, 2.0, 2.0, 1.0]


def test_true_masses_fill_an_empty_answer_at_the_prompt(monkeypatch, tmp_path):
    _, rows = _run_replay_stack(
        monkeypatch, tmp_path, readings=(0.0, 1.0, 2.0), true_masses_g=[30, 50],
        pick_episodes=[0, 1], place_left_episodes=[4, 5], place_right_episodes=[6, 7],
    )
    assert [r["true_mass_g"] for r in rows] == ["30.0", "50.0"]


def test_auto_config_needs_a_definite_end():
    base = {"weigh_session_dir": "x", "pick_source": "replay", "place_source": "replay", "replay_repo_id": "u/d",
            "place_left_episode": 2, "place_right_episode": 3, "auto": True}
    with pytest.raises(ValueError, match="definite end"):
        WeightSortStrategyConfig(**{**base, "pick_episode": 0}).validate()
    WeightSortStrategyConfig(**{**base, "pick_episode": 0, "n_trials": 4}).validate()
    WeightSortStrategyConfig(**{**base, "pick_episodes": [0, 1]}).validate()
    with pytest.raises(ValueError, match="true_masses_g"):
        WeightSortStrategyConfig(**{**base, "pick_episodes": [0], "true_masses_g": [0.0]}).validate()


def test_place_episodes_config():
    ok = {"weigh_session_dir": "x", "pick_source": "replay", "place_source": "replay", "replay_repo_id": "u/d",
          "pick_episodes": [0, 1], "place_left_episodes": [4, 5], "place_right_episodes": [6, 7]}
    cfg = WeightSortStrategyConfig(**ok)
    cfg.validate()
    assert cfg.replay_episodes() == {"pick_0": 0, "pick_1": 1, "place_left_0": 4, "place_left_1": 5,
                                     "place_right_0": 6, "place_right_1": 7}
    assert cfg.place_clip_name("left", 1) == "place_left_1"
    mixed = WeightSortStrategyConfig(**{**ok, "place_right_episodes": [], "place_right_episode": 3})
    mixed.validate()  # one bin with a list, the other with a single clip
    assert mixed.place_clip_name("right", 1) == "place_right"
    with pytest.raises(ValueError, match="not both"):
        WeightSortStrategyConfig(**{**ok, "place_left_episode": 4}).validate()
    with pytest.raises(ValueError, match=">= 0"):
        WeightSortStrategyConfig(**{**ok, "place_left_episodes": [4, -1]}).validate()
    with pytest.raises(ValueError, match="place_source=replay"):
        WeightSortStrategyConfig(**{**ok, "place_source": "policy", "pick_source": "policy",
                                    "pick_episodes": []}).validate()


@pytest.mark.dataset
def test_load_replay_clip_from_dataset(tmp_path):
    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.trajectory_replay import load_replay_clip

    features = {"action": {"dtype": "float32", "shape": (6,), "names": NAMES}}
    ds = LeRobotDataset.create("local/replay_test", fps=30, features=features, root=tmp_path / "ds",
                               use_videos=False)
    for episode, task in enumerate(["Pick up the object", "Place the object in the left bin"]):
        for i in range(4):
            ds.add_frame({"action": np.full(6, episode * 10 + i, dtype=np.float32), "task": task})
        ds.save_episode()
    ds.finalize()

    clip = load_replay_clip("local/replay_test", tmp_path / "ds", 1)
    assert clip.task == "Place the object in the left bin" and clip.fps == 30
    assert [a["elbow_flex.pos"] for a in clip.actions] == [10.0, 11.0, 12.0, 13.0]


@pytest.mark.dataset
def test_load_replay_clip_expands_home_and_rejects_missing_root(tmp_path, monkeypatch):
    """Regression: --strategy.replay_root=~/... reaches the program unexpanded; it then fell back
    to the Hub and failed with a 404 for the local repo id."""
    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.trajectory_replay import load_replay_clip

    features = {"action": {"dtype": "float32", "shape": (6,), "names": NAMES}}
    ds = LeRobotDataset.create("local/replay_home", fps=30, features=features,
                               root=tmp_path / "datasets" / "replay_home", use_videos=False)
    for i in range(3):
        ds.add_frame({"action": np.full(6, i, dtype=np.float32), "task": "Pick up the object"})
    ds.save_episode()
    ds.finalize()

    monkeypatch.setenv("HOME", str(tmp_path))
    clip = load_replay_clip("local/replay_home", "~/datasets/replay_home", 0)
    assert clip.task == "Pick up the object" and len(clip.actions) == 3

    with pytest.raises(FileNotFoundError, match="replay_root"):
        load_replay_clip("local/replay_home", "~/datasets/does_not_exist", 0)


def test_weight_sort_full_format_sets_state_flags(monkeypatch, tmp_path):
    """Full format: one instruction for pick and place; the policy sees (weighed, is_heavy)."""
    from threading import Event
    from types import SimpleNamespace

    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighReference, WeighRoutineConfig
    from lerobot.robots.so_follower.weight_sort_episode import WeighFlagsObservationStep

    robot = _ArmWithGripperCurrent(_pos({**POSE, "gripper": 60.0}))
    engine = _FakeEngine()
    flags = WeighFlagsObservationStep()
    seen = []

    def fake_policy_step(obs_processed, obs_raw, ctx, interpolator, timer=None):
        seen.append((engine.task, flags.weighed, flags.is_heavy))
        if not flags.weighed:  # picking
            robot.send_action({"gripper.pos": 20.0, "shoulder_lift.pos": robot.q["shoulder_lift.pos"] - 1.0})
        else:
            robot.send_action({"gripper.pos": 60.0})

    monkeypatch.setattr(ws, "send_next_action", fake_policy_step)
    answers = iter(["", "50", "q"])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))

    cfg = ws.WeightSortStrategyConfig(weigh_session_dir="unused", output_dir=str(tmp_path), heavy_bin="right",
                                      pick_timeout_s=10.0, place_duration_s=0.05, grasp_hold_s=0.0,
                                      episode_format="full")
    cfg.validate()
    strategy = ws.WeightSortStrategy(cfg)
    strategy._engine, strategy._interpolator = engine, _FakeInterpolator()
    strategy._reference = WeighReference([3.1, 3.3, 3.2], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up", "s")
    strategy._pin_ctx = build_pinocchio_context("so101_follower")
    strategy._grasp = ws.GraspDetector(cfg.holding_min_gripper_current, cfg.grasp_hold_s, cfg.lift_min_m)
    strategy._empty_means, strategy._empty_ref_trial = None, -1
    strategy._out = tmp_path
    strategy._flags = flags
    readings = iter([{"fz_slef_up": 0.0}, {"fz_slef_up": 5.0}])
    monkeypatch.setattr(
        strategy, "_weigh_once", lambda keep_grip=False: SimpleNamespace(means=next(readings), strokes=[])
    )
    monkeypatch.setattr(strategy, "return_to_initial_position", lambda hw: True)
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(shutdown_event=Event(), cadence_report=None,
                                cfg=SimpleNamespace(fps=1000, use_torch_compile=False)),
        hardware=SimpleNamespace(robot_wrapper=robot),
        processors=SimpleNamespace(robot_observation_processor=lambda obs: obs),
    )
    strategy.run(ctx)

    tasks = [e for e in engine.log if e.startswith("set_task")]
    assert tasks == [f"set_task:{cfg.full_task}", f"set_task:{cfg.full_task}"]
    assert all(w == 0.0 for task, w, h in seen[:1])  # pick sees (0, 0)
    assert seen[-1] == (cfg.full_task, 1.0, 1.0)  # place sees (1, heavy)
    with open(tmp_path / "trials.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["bin"] == "right" and row["place_task"] == cfg.full_task


def test_full_format_needs_policy_phases():
    with pytest.raises(ValueError):
        WeightSortStrategyConfig(weigh_session_dir="x", episode_format="full", place_source="replay").validate()
    with pytest.raises(ValueError):
        WeightSortStrategyConfig(weigh_session_dir="x", episode_format="middle").validate()


def test_weight_sort_policy_weighs_one_stroke(monkeypatch, tmp_path):
    """weigh_by=policy: the policy picks, moves to the weigh pose and makes one stroke; the program
    only watches the TCP height, classifies the stroke and flips the flags to (1, heavy)."""
    from threading import Event
    from types import SimpleNamespace

    import lerobot.robots.so_follower.dynamics.weigh_routine as wr
    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighReference, WeighRoutineConfig
    from lerobot.robots.so_follower.weight_classifier import WeightClassifier
    from lerobot.robots.so_follower.weight_sort_episode import WeighFlagsObservationStep

    fps = 100
    weigh_pose = np.array([0.0, -40.0, 30.0, 60.0, 0.0, 0.0])
    # TCP height: 1 cm per degree of shoulder_lift above the table pose
    monkeypatch.setattr(wr, "tcp_jacobian_z", lambda q, ctx: (np.array([0, 0, 0.01 * (-20.0 - q[1]) + 0.05]),
                                                              np.ones((3, 6))))
    robot = _ArmWithGripperCurrent(_pos({**POSE, "gripper": 60.0}))
    engine = _FakeEngine()
    flags = WeighFlagsObservationStep()
    seen = []
    # policy script: close, lift 10 deg, go to the weigh pose, one 10 deg stroke, then place
    plan = [{"gripper.pos": 20.0}] * 3
    plan += [{"shoulder_lift.pos": -20.0 - i} for i in range(1, 11)] + [{}] * 20
    plan += [{"shoulder_lift.pos": -40.0}] * 5
    plan += [{"shoulder_lift.pos": -40.0 - 10 * i / 30} for i in range(1, 31)] + [{}] * 10
    plan += [{"shoulder_lift.pos": -50.0 + 10 * i / 30} for i in range(1, 31)] + [{}] * 30

    def fake_policy_step(obs_processed, obs_raw, ctx, interpolator, timer=None):
        seen.append((engine.task, flags.weighed, flags.is_heavy))
        step = plan.pop(0) if plan else {"gripper.pos": 60.0}
        robot.send_action(step)

    monkeypatch.setattr(ws, "send_next_action", fake_policy_step)
    answers = iter(["", "50", "q"])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))

    cfg = ws.WeightSortStrategyConfig(weigh_session_dir="unused", output_dir=str(tmp_path), heavy_bin="right",
                                      place_duration_s=0.1, grasp_hold_s=0.1, lift_min_m=0.08,
                                      episode_format="full", weigh_by="policy", classifier_path="model.json")
    cfg.validate()
    strategy = ws.WeightSortStrategy(cfg)
    strategy._engine, strategy._interpolator = engine, _FakeInterpolator()
    strategy._reference = WeighReference([3.1], WeighRoutineConfig(stroke_duration_s=0.3, edge_s=0.05), "pose.json",
                                         "delta_fz_slef_up", "s")
    strategy._routine = SimpleNamespace(cfg=strategy._reference.routine)
    strategy._weigh_pose = weigh_pose
    strategy._pin_ctx = None
    strategy._classifier = WeightClassifier(feature_names=("fz_up_s0",), segmentation="height",
                                            mean=[0.0], scale=[1.0], weights=[5.0], bias=0.0)
    strategy._empty_means, strategy._empty_ref_trial = None, -1
    strategy._empty_summary = None
    strategy._out = tmp_path
    strategy._flags = flags

    def empty_weighing(keep_grip=False):  # the empty reference: no force at all
        frames = {"phase": np.array(["hold"]), "stroke": np.array([-1]), "tcp_z": np.zeros(1),
                  "fz": np.zeros(1), "fz_slef": np.zeros(1)}
        return SimpleNamespace(means={"fz_up": 0.0, "fz_slef_up": 0.0}, strokes=[], frames=frames)

    monkeypatch.setattr(strategy, "_weigh_once", empty_weighing)
    import lerobot.robots.so_follower.weight_sort_episode as wse

    monkeypatch.setattr(wse, "weighing_summaries",
                        lambda frames, cfg: {"weigh_means_height": {"fz_up": 0.0, "fz_slef_up": 0.0},
                                             "strokes_height": [], "weigh_means": {}, "strokes": []})
    fed = []

    class _Estimator:
        def __call__(self, obs):  # the heavy box: +1 N on the way up
            fed.append(obs["shoulder_lift.pos"])
            going_up = len(fed) > 1 and obs["shoulder_lift.pos"] < fed[-2]
            return {"shoulder_lift.estimated/tau_ext": 0.0, "elbow_flex.estimated/tau_ext": 0.0,
                    "tcp/wrench/fz": 1.0 if going_up else 0.0}

        def reset(self):
            fed.clear()

    strategy._weigh_pipeline = _Estimator()
    monkeypatch.setattr(strategy, "return_to_initial_position", lambda hw: True)
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(shutdown_event=Event(), cadence_report=None,
                                cfg=SimpleNamespace(fps=fps, use_torch_compile=False)),
        hardware=SimpleNamespace(robot_wrapper=robot),
        processors=SimpleNamespace(robot_observation_processor=lambda obs: obs),
    )
    strategy.run(ctx)

    assert [e for e in engine.log if e.startswith("set_task")] == [f"set_task:{cfg.full_task}"]
    assert seen[0] == (cfg.full_task, 0.0, 0.0)
    assert seen[-1] == (cfg.full_task, 1.0, 1.0)
    with open(tmp_path / "trials.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["pick_ok"] == "1" and row["bin"] == "right" and row["policy_strokes"] == "1"


def test_policy_weighing_needs_full_format_and_classifier():
    with pytest.raises(ValueError, match="episode_format=full"):
        WeightSortStrategyConfig(weigh_session_dir="x", weigh_by="policy", classifier_path="m.json").validate()
    with pytest.raises(ValueError, match="classifier_path"):
        WeightSortStrategyConfig(weigh_session_dir="x", weigh_by="policy", episode_format="full").validate()


def test_stage_outputs_are_labelled_and_read():
    """A B1 checkpoint with 6 + 7 action dims: the extra dims get the stage names (the follower
    ignores them), and the strategy reads the stage with the largest output."""
    from types import SimpleNamespace

    import lerobot.rollout.strategies.weight_sort as ws
    from lerobot.robots.so_follower.weight_sort_episode import STAGE_NAMES

    keys = list(NAMES)
    policy = SimpleNamespace(output_features={"action": SimpleNamespace(shape=(13,))},
                             action_feature_names=NAMES + list(STAGE_NAMES))
    ctx = SimpleNamespace(runtime=SimpleNamespace(cfg=SimpleNamespace(policy=policy)),
                          data=SimpleNamespace(ordered_action_keys=keys))
    assert ws.WeightSortStrategy._attach_stage_outputs(ctx) is True
    assert keys == NAMES + list(STAGE_NAMES)
    action = {name: 0.1 for name in STAGE_NAMES} | {"stage/weigh_down": 0.8}
    assert ws._stage_from_action(action) == "weigh_down"

    plain = SimpleNamespace(runtime=SimpleNamespace(cfg=SimpleNamespace(
        policy=SimpleNamespace(output_features={"action": SimpleNamespace(shape=(6,))}))),
        data=SimpleNamespace(ordered_action_keys=list(NAMES)))
    assert ws.WeightSortStrategy._attach_stage_outputs(plain) is False


def _scripted_module():
    import importlib.util

    path = Path(__file__).parents[3] / "scripts" / "hpi_sort_by_weight_scripted.py"
    spec = importlib.util.spec_from_file_location("hpi_sort_by_weight_scripted", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scripted_observed_robot_forwards_and_calls_hooks():
    module = _scripted_module()
    robot = _ArmWithGripperCurrent(_pos(POSE))
    robot.bus = "the bus"
    observed = module.ObservedRobot(robot)
    seen, ticks = [], []
    observed.observation_hooks.append(seen.append)
    observed.tick_hooks.append(lambda obs, action: ticks.append((obs["elbow_flex.pos"], action)))
    obs = observed.get_observation()
    assert obs["gripper.current_raw"] == 20.0 and seen == [obs]  # the robot's own observation (gripper < 35)
    observed.send_action({"elbow_flex.pos": 31.0})
    assert robot.sent[-1] == {"elbow_flex.pos": 31.0}
    assert ticks == [(31.0, {"elbow_flex.pos": 31.0})]  # observation read after the command
    assert len(seen) == 2
    assert observed.bus == "the bus"  # anything else is forwarded


def test_scripted_rerun_hooks_log_without_a_viewer():
    rr = pytest.importorskip("rerun")
    module = _scripted_module()
    rr.init("weight_sort_test")
    rr.memory_recording()  # nothing is spawned or sent
    module.log_rerun_observation(_pos(POSE))
    module.log_rerun_action(_pos(POSE), {"elbow_flex.pos": 31.0})


def test_weigh_routine_read_calls_the_observer():
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighRoutine, WeighRoutineConfig

    seen = []
    routine = WeighRoutine(_ArmWithGripperCurrent(_pos(POSE)), lambda obs: {**obs, "processed": True}, None,
                           WeighRoutineConfig())
    routine.read()
    routine.observer = seen.append
    out = routine.read()
    assert seen == [out] and out["processed"]


def test_scripted_cli_parses_display_options():
    import draccus

    module = _scripted_module()
    args = ["--robot.type=so101_follower", "--robot.port=/dev/null", "--robot.id=orange_robot",
            "--display_data=true", "--strategy.weigh_session_dir=s"]
    cfg = draccus.parse(module.ScriptedSortConfig, args=args)
    assert cfg.display_data and cfg.display_ip is None


class _FlickeringGripperArm(_ArmWithGripperCurrent):
    """Holding current that reads 0 on every 4th observation, as the real gripper sometimes does."""

    calls = 0

    def get_observation(self):
        obs = super().get_observation()
        self.calls += 1
        if self.calls % 4 == 0:
            obs["gripper.current_raw"] = 0.0
        return obs


def test_grip_checks_survive_single_zero_current_readings(monkeypatch, tmp_path):
    """Regression (2026-12-08): the pick and grip checks read the current once, so a momentary 0 while
    the box was held failed good picks. They now judge the median over ~0.3 s."""
    _, rows = _run_replay_stack(
        monkeypatch, tmp_path, readings=(0.0, 1.0, 2.0, 1.0, 2.0), robot_cls=_FlickeringGripperArm,
        pick_episodes=[0, 1, 2, 3], place_left_episodes=[4, 5], place_right_episodes=[6, 7],
    )
    assert [r["pick_ok"] for r in rows] == ["1", "1", "1", "1"]
    assert [r["bin"] for r in rows] == ["left", "right", "left", "right"]
