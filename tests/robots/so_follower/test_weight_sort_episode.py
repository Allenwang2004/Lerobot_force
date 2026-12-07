"""Phase logic of the recorded weight-sorting episode (no hardware, no Pinocchio)."""

from __future__ import annotations

import numpy as np

from lerobot.robots.so_follower.dynamics.weigh_routine import WeighRoutineConfig
from lerobot.robots.so_follower.leader_alignment import SO_MOTORS
from lerobot.robots.so_follower.weight_sort_episode import (
    FLAG_NAMES,
    VELOCITY_NAMES,
    FEATURES,
    FullEpisodeController,
    PolicyWeighMonitor,
    WeighFlagsObservationStep,
    bin_for,
    height_strokes,
    linear_joint_path,
    stroke_blocks,
)
from lerobot.robots.so_follower.weight_sort_dataset import flag_outputs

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
    arm = lift.copy()  # the follower reaches each scripted target by the next tick
    while ctl.phase in ("to_weigh", "weigh"):
        step = tick(arm, lift)
        assert step.mode == "script"
        sent.append([step.action[f"{m}.pos"] for m in SO_MOTORS])
        arm = np.asarray(sent[-1])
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
    # the scripted stroke is found again from the TCP height alone
    assert {s["direction"] for s in entry["strokes_height"]} == {"up", "down"}
    assert np.isfinite(entry["weigh_means_height"]["fz_slef_up"])
    # stroke blocks: warm-up before, the final hold after
    blocks = entry["stroke_blocks"]
    n_hold = round(WEIGH.hold_s * FPS)
    assert blocks[0][0] == seg["weigh"][0] + round(WEIGH.warmup_s * FPS)
    assert blocks[-1][1] + n_hold == seg["weigh"][1]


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


def test_weigh_flags_step_builds_positions_velocities_flags():
    step = WeighFlagsObservationStep()
    values = {**_values(POSE), "shoulder_lift.vel_hw": -12.0, "elbow_flex.vel_hw": 7.0}
    state = step.observation(dict(values))["observation.state"]
    assert state.shape == (len(SO_MOTORS) + len(VELOCITY_NAMES) + len(FLAG_NAMES),) == (10,)
    np.testing.assert_allclose(state[:6], POSE)
    assert list(state[6:]) == [-12.0, 7.0, 0.0, 0.0]
    step.set(weighed=True, is_heavy=True)
    assert list(step.observation(dict(values))["observation.state"][8:]) == [1.0, 1.0]


def _stroke_profile(fps: float, rise_m: float = 0.1, move_s: float = 1.5, hold_s: float = 0.5):
    """TCP height of hold, up, hold, down, hold at constant speed; (T,) m and the up/down masks."""
    n_hold, n_move = round(hold_s * fps), round(move_s * fps)
    up = np.linspace(0, rise_m, n_move + 1)[1:]
    z = np.concatenate(
        [np.zeros(n_hold), up, np.full(n_hold, rise_m), up[::-1] - rise_m / n_move, np.zeros(n_hold)]
    )
    phase = np.array(
        ["hold"] * n_hold + ["up"] * n_move + ["hold"] * n_hold + ["down"] * n_move + ["hold"] * n_hold
    )
    return 0.2 + z, phase


def test_height_strokes_cut_one_stroke_by_height():
    z, phase = _stroke_profile(FPS)
    forces = {
        "fz": np.where(phase == "up", 1.0, np.where(phase == "down", -1.0, 0.0)),
        "fz_slef": np.zeros(len(z)),
    }
    rows = height_strokes(z, forces, FPS, edge_s=0.25)
    assert [(r["stroke"], r["direction"]) for r in rows] == [(0, "up"), (0, "down")]
    assert rows[0]["fz"] == 1.0 and rows[1]["fz"] == -1.0  # only frames of the move itself
    # the move itself minus the edge; the hold frame next to it may count (central differences)
    assert abs(rows[0]["n_frames"] - (round(1.5 * FPS) - round(0.25 * FPS))) <= 1


def test_keep_one_stroke_cuts_the_later_strokes():
    cfg = WEIGH.__class__(warmup_s=0.1, n_strokes=3, hold_s=0.1, stroke_duration_s=0.2, edge_s=0.0, fps=FPS)
    blocks = stroke_blocks(100, cfg)
    assert blocks[0][0] == 103 and all(b[1] == c[0] for b, c in zip(blocks, blocks[1:], strict=False))
    entry = {
        "length": 400,
        "segments": {"weigh": [100, blocks[-1][1] + 3]},
        "is_heavy": True,
        "stroke_blocks": blocks,
        "weigh": {"hold_s": cfg.hold_s, "fps": cfg.fps},
    }
    (out,) = flag_outputs([entry], "task", keep_strokes=1)
    assert out.drop == [(blocks[1][0], blocks[2][1])]
    # weighed flips where the kept down move ends, before the hold that follows it
    assert out.flags(blocks[0][1] - 1) == (0.0, 0.0) and out.flags(blocks[0][1]) == (1.0, 1.0)
    full = flag_outputs([entry], "task")[0]
    assert (
        full.drop == [] and full.flags(blocks[2][1]) == (1.0, 1.0) and full.flags(blocks[2][1] - 1)[0] == 0.0
    )
    # rest before the first stroke: 0.1 s warm-up + 0.1 s hold = 6 frames recorded, keep 3
    (short,) = flag_outputs([entry], "task", keep_strokes=1, pre_stroke_hold_s=0.1)
    first_up = blocks[0][0] + 3
    assert short.drop == [(103, first_up), (blocks[1][0], blocks[2][1])]


def test_policy_weigh_monitor_sees_the_stroke():
    pose = np.array([0.0, 10.0, 60.0, -40.0, 90.0, 30.0])
    monitor = PolicyWeighMonitor(pose, FPS, grasp_hold_s=0.2, lift_min_m=0.05)
    t = 0.0

    def feed(q, current, z, fz=0.0):
        nonlocal t
        t += 1 / FPS
        return monitor.update(t, q, current, z, {f: fz for f in FEATURES})

    away = pose + np.array([30.0, 0, 0, 0, 0, 0])
    for z in np.linspace(0.05, 0.15, 30):  # squeeze and lift 10 cm
        feed(away, 20.0, z)
    assert monitor.phase == "approach"
    feed(away, 20.0, 0.2)
    assert monitor.phase == "approach"  # not at the weigh pose yet
    z, phase = _stroke_profile(FPS)
    done_at = None
    for i, (zi, ph) in enumerate(zip(z, phase, strict=True)):
        feed(pose, 20.0, zi, fz=1.0 if ph == "up" else 0.0)
        if done_at is None and monitor.phase == "done":
            done_at = i
    # done as soon as the TCP is back (within 1 cm), not after the final hold
    last_down = int(np.flatnonzero(phase == "down")[-1])
    assert done_at is not None and last_down - 5 <= done_at <= last_down
    rows = monitor.strokes(WEIGH.__class__(stroke_duration_s=1.5, edge_s=0.25, fps=FPS))
    assert [r["direction"] for r in rows] == ["up", "down"] and rows[0]["fz"] == 1.0


def test_policy_weigh_monitor_times_out_without_a_stroke():
    pose = np.zeros(6)
    monitor = PolicyWeighMonitor(pose, FPS, grasp_hold_s=0.0, lift_min_m=0.01, timeout_s=1.0)
    monitor.update(0.0, pose, 20.0, 0.10, {})
    monitor.update(0.1, pose, 20.0, 0.12, {})
    for i in range(60):
        monitor.update(0.2 + i / FPS, pose, 20.0, 0.12, {f: 0.0 for f in FEATURES})
    assert monitor.phase == "failed"


def test_end_pose_check_refuses_until_ready_or_rest():
    from lerobot.robots.so_follower.weight_sort_episode import EndPoseCheck

    check = EndPoseCheck(tcp_position=lambda q: np.array([0.30 - 0.001 * q[0], 0.0, 0.002 * q[1]]))

    def obs(q, gripper=100.0, current=0.0):
        values = {f"{m}.pos": float(v) for m, v in zip(SO_MOTORS, q, strict=True)}
        values.update({"gripper.pos": gripper, "gripper.current_raw": current})
        return values

    ready = [0.0, 70.0, 0.0, 0.0, 0.0, 100.0]  # TCP 14 cm high, 1.5 cm from the stack
    assert check.blocker(obs(ready), last_box=False) is None
    assert "raise" in check.blocker(obs([0.0, 40.0, 0, 0, 0, 100.0]), last_box=False)
    assert "over the stack" in check.blocker(obs([200.0, 70.0, 0, 0, 0, 100.0]), last_box=False)
    assert "open" in check.blocker(obs(ready, gripper=10.0), last_box=False)
    assert "holds" in check.blocker(obs(ready, current=20.0), last_box=False)
    assert "rest pose" in check.blocker(obs(ready), last_box=True)
    assert check.blocker(obs([-8.5, -101.5, 96.8, 79.3, 86.5, 0.4]), last_box=True) is None

    ctl = _controller()
    ctl.end_pose = check
    ctl.start_episode(last_box=True)
    ctl.step(_values(POSE, 3.0), _values(POSE), 0.0)
    assert ctl.end_blocker() is None  # only the place is checked
