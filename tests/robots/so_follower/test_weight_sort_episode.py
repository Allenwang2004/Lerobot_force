"""Phase logic of the recorded weight-sorting episode (no hardware, no Pinocchio)."""

from __future__ import annotations

import numpy as np

from lerobot.robots.so_follower.dynamics.weigh_routine import WeighRoutineConfig
from lerobot.robots.so_follower.leader_alignment import SO_MOTORS
from lerobot.robots.so_follower.weight_sort_episode import (
    FLAG_NAMES,
    FullEpisodeController,
    WeighFlagsObservationStep,
    bin_for,
    linear_joint_path,
)

FPS = 30.0
WEIGH = WeighRoutineConfig(warmup_s=0.1, n_strokes=1, hold_s=0.1, stroke_duration_s=0.2, edge_s=0.0, fps=FPS)
POSE = np.array([0.0, 10.0, 60.0, -40.0, 90.0, 30.0])


def _tcp_z(q: np.ndarray) -> float:
    return 0.3 - 0.01 * q[1]  # shoulder_lift down (more negative) raises the TCP 1 cm per degree


def _stroke_top(q: np.ndarray) -> np.ndarray:
    top = np.array(q, dtype=float)
    top[1] -= 10.0
    top[2] -= 5.0
    return top


def _values(q: np.ndarray, current: float = 20.0) -> dict[str, float]:
    obs = {f"{m}.pos": float(v) for m, v in zip(SO_MOTORS, q, strict=True)}
    obs["gripper.current_raw"] = current
    obs["shoulder_lift.estimated/tau_ext"] = 0.1
    obs["elbow_flex.estimated/tau_ext"] = 0.05
    obs["tcp/wrench/fz"] = 1.0
    return obs


def _controller() -> FullEpisodeController:
    return FullEpisodeController(
        weigh_pose=POSE, tcp_z=_tcp_z, stroke_top=_stroke_top, weigh=WEIGH, report=lambda s: None
    )


def test_full_episode_segments():
    ctl = _controller()
    ctl.start_episode()
    t = 0.0
    q = np.array([20.0, 30.0, 70.0, -30.0, 90.0, 5.0])
    modes = []

    def tick(obs_q, leader_q, current=20.0):
        nonlocal t
        step = ctl.step(
            _values(obs_q, current),
            {f"{m}.pos": float(v) for m, v in zip(SO_MOTORS, leader_q, strict=True)},
            t,
        )
        t += 1 / FPS
        modes.append(step.mode)
        return step

    for _ in range(5):  # approaching, not squeezing
        tick(q, q, current=3.0)
    lift = q.copy()
    while ctl.phase == "pick":  # squeeze, then lift 1 deg (1 cm) per tick
        tick(lift, lift)
        lift[1] -= 1.0
    n_pick = len(modes)
    assert ctl._bounds["pick"] == n_pick
    # the lift check needs 8 cm above the squeeze start, held 0.5 s
    assert 30.0 - lift[1] - 1.0 >= 8.0

    sent = []
    while ctl.phase in ("to_weigh", "weigh"):
        step = tick(lift, lift)
        assert step.mode == "script"
        sent.append([step.action[f"{m}.pos"] for m in SO_MOTORS])
    sent = np.asarray(sent)
    bottom = POSE.copy()
    bottom[5] = lift[5]  # the operator's gripper command is kept
    np.testing.assert_allclose(sent[-1], bottom)
    assert np.all(sent[:, 5] == lift[5])

    # alignment: leader far away -> paused (not recorded); then aligned for 1 s -> place
    far = bottom + np.array([0, 20.0, 0, 0, 0, 0])
    for _ in range(3):
        assert tick(bottom, far).mode == "pause"
    while ctl.phase == "align":
        step = tick(bottom, bottom)
    assert step.mode == "teleop"
    for _ in range(10):
        assert tick(bottom, bottom).mode == "teleop"

    entry = ctl.finish_episode()
    recorded = sum(m != "pause" for m in modes)
    seg = entry["segments"]
    assert entry["length"] == recorded
    assert seg["pick"] == [0, n_pick]
    assert seg["pick"][1] == seg["to_weigh"][0] and seg["to_weigh"][1] == seg["weigh"][0]
    n_weigh = len(sent) - (seg["to_weigh"][1] - seg["to_weigh"][0])
    assert seg["weigh"][1] - seg["weigh"][0] == n_weigh
    assert seg["place"][0] == seg["weigh"][1] and seg["place"][1] == recorded
    assert {s["direction"] for s in entry["strokes"]} == {"up", "down"}
    assert np.isfinite(entry["weigh_means"]["fz_slef_up"])


def test_episode_ending_before_place_is_incomplete():
    ctl = _controller()
    ctl.start_episode()
    ctl.step(_values(POSE, 3.0), _values(POSE), 0.0)
    assert ctl.finish_episode() is None


def test_linear_joint_path_and_bins():
    path = linear_joint_path(np.zeros(6), np.array([10.0, 0, 0, 0, 0, 50.0]), speed_deg_s=20.0, fps=30.0)
    assert len(path) == 15 and np.allclose(path[-1], [10.0, 0, 0, 0, 0, 50.0])
    assert bin_for(50.0, (30.0, 50.0), "right") == (True, "right")
    assert bin_for(30.0, (30.0, 50.0), "right") == (False, "left")


def test_weigh_flags_step_appends_flags_last():
    step = WeighFlagsObservationStep()
    obs = step.observation(_values(POSE))
    assert obs["observation.state"].shape == (len(SO_MOTORS) + len(FLAG_NAMES),)
    np.testing.assert_allclose(obs["observation.state"][:6], POSE)
    assert list(obs["observation.state"][6:]) == [0.0, 0.0]
    step.set(weighed=True, is_heavy=True)
    assert list(step.observation(_values(POSE))["observation.state"][6:]) == [1.0, 1.0]
