"""Tests for the scripted weighing routine (no hardware).

Run:
    conda run -n lerobot python -m pytest tests/robots/so_follower/dynamics/test_weigh_routine.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lerobot.robots.so_follower.dynamics.weigh_routine import (
    ARM_JOINTS,
    PHASE_DOWN,
    PHASE_HOLD,
    PHASE_UP,
    WeighReference,
    WeighRoutine,
    WeighRoutineConfig,
    build_stroke_trajectory,
    classify_against_baseline,
    classify_two_references,
    reference_separation,
    run_means,
    summarize_strokes,
    vertical_force_from_joints,
)

URDF_PATH = Path(__file__).parents[4] / "src/lerobot/robots/so_follower/SOARM101/SO101/so101_new_calib.urdf"
try:
    import pinocchio  # noqa: F401

    _PIN_OK = True
except ImportError:
    _PIN_OK = False
requires_pin_urdf = pytest.mark.skipif(not (_PIN_OK and URDF_PATH.exists()), reason="pinocchio or URDF missing")

MOTORS = ARM_JOINTS + ["gripper"]
# Typical weigh pose: arm in front, gripper pointing down-forward (deg; gripper 0-100).
Q_POSE = np.array([0.0, -20.0, 30.0, 60.0, 0.0, 30.0])


def test_trajectory_shape_and_phases():
    cfg = WeighRoutineConfig(n_strokes=2, stroke_duration_s=1.0, hold_s=0.5, warmup_s=1.0, fps=30)
    bottom, top = np.zeros(6), np.array([0, 10, -5, 0, 0, 0], float)
    targets, phases, strokes = build_stroke_trajectory(bottom, top, cfg)
    assert targets.shape == (len(phases), 6) == (len(strokes), 6)
    assert phases.count(PHASE_UP) == phases.count(PHASE_DOWN) == 2 * 30
    # every up stroke ends exactly at the top, every down stroke at the bottom
    up_end = [i for i in range(len(phases) - 1) if phases[i] == PHASE_UP and phases[i + 1] != PHASE_UP]
    down_end = [i for i in range(len(phases) - 1) if phases[i] == PHASE_DOWN and phases[i + 1] != PHASE_DOWN]
    for i in up_end:
        np.testing.assert_allclose(targets[i], top)
    for i in down_end:
        np.testing.assert_allclose(targets[i], bottom)
    assert set(strokes[np.array(phases) == PHASE_HOLD]) == {-1}
    # constant joint velocity inside a stroke
    up = targets[np.array(phases) == PHASE_UP][:30]
    np.testing.assert_allclose(np.diff(up[:, 1]), 10 / 30)


def test_vertical_force_from_joints_inverts_jacobian():
    jz = np.array([0.21, -0.12])
    fz = 3.7
    assert vertical_force_from_joints(jz * fz, jz) == pytest.approx(fz)


def test_summarize_drops_edges_and_averages():
    cfg = WeighRoutineConfig(edge_s=0.1, fps=30)  # 3 frames dropped
    phase = [PHASE_UP] * 10 + [PHASE_DOWN] * 10
    stroke = [0] * 20
    fz = np.r_[np.full(3, 100.0), np.full(7, 2.0), np.full(3, -100.0), np.full(7, -1.0)]
    rows = summarize_strokes({"phase": np.array(phase), "stroke": np.array(stroke), "fz": fz, "fz_slef": fz}, cfg)
    assert [(r["direction"], r["n_frames"], r["fz"]) for r in rows] == [("up", 7, 2.0), ("down", 7, -1.0)]
    means = run_means(rows)
    assert means["fz_up"] == 2.0 and means["fz_slef_down"] == -1.0


def test_classify_against_baseline():
    base = [3.0, 3.2, 2.8, 3.1, 2.9]  # sd ~0.158
    assert classify_against_baseline(4.0, base).label == "HEAVIER"
    assert classify_against_baseline(2.0, base).label == "LIGHTER"
    assert classify_against_baseline(3.1, base).label == "UNSURE"
    with pytest.raises(ValueError):
        classify_against_baseline(3.0, [3.0])


def test_approach_waypoints_bring_the_elbow_from_above():
    from lerobot.robots.so_follower.dynamics.weigh_routine import approach_waypoints

    target = np.array([-38.0, -2.0, 63.0, -44.0, -90.0, 0.0])
    from_below = np.array([-9.0, -24.0, 42.0, -10.0, -98.0, 35.0])  # after a pick and lift (plan B)
    legs = approach_waypoints(from_below, target, 8.0)
    assert len(legs) == 2
    assert legs[0][2] == pytest.approx(71.0) and np.allclose(np.delete(legs[0], 2), np.delete(target, 2))
    assert np.allclose(legs[1], target)
    from_home = np.array([-4.0, -4.0, 96.0, -80.0, -97.0, 35.0])  # the reference sessions' arrival
    assert len(approach_waypoints(from_home, target, 8.0)) == 1
    assert len(approach_waypoints(from_below, target, 0.0)) == 1  # disabled


def test_classify_two_references_sorts_at_the_midpoint():
    light, heavy = [0.9, 1.0, 1.1], [1.9, 2.0, 2.1]  # means 1.0 / 2.0, pooled sd 0.1, threshold 1.5
    # A reading at the light mean is UNSURE against one baseline but LIGHTER between two references.
    assert classify_against_baseline(1.0, light).label == "UNSURE"
    assert classify_two_references(1.0, light, heavy).label == "LIGHTER"
    v = classify_two_references(1.6, light, heavy)
    assert v.label == "HEAVIER" and v.z_score == pytest.approx(1.0)
    assert classify_two_references(1.4, light, heavy).label == "LIGHTER"
    assert all(classify_two_references(x, light, heavy).label == "LIGHTER" for x in light)
    assert all(classify_two_references(x, light, heavy).label == "HEAVIER" for x in heavy)

    sep = reference_separation(light, heavy)
    assert sep["threshold"] == pytest.approx(1.5)
    assert sep["pooled_sd"] == pytest.approx(0.1)
    assert sep["separation_sd"] == pytest.approx(10.0)

    with pytest.raises(ValueError):  # heavy reference not above the light one
        classify_two_references(1.0, heavy, light)
    with pytest.raises(ValueError):  # fewer than 2 runs of a reference
        classify_two_references(1.0, light, [2.0])


def test_weigh_reference_classify_dispatches():
    one = WeighReference([0.9, 1.0, 1.1], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up", "s")
    two = WeighReference([0.9, 1.0, 1.1], WeighRoutineConfig(), "pose.json", "delta_fz_slef_up", "s",
                         heavy_deltas=[1.9, 2.0, 2.1])
    assert not one.two_references and two.two_references
    assert one.classify(1.0).label == "UNSURE"
    assert two.classify(1.0).label == "LIGHTER"


class _FakeRobot:
    """Tracks commanded positions perfectly."""

    def __init__(self, q0):
        self.q = np.asarray(q0, float).copy()
        self.sent = []

    def get_observation(self):
        obs = {f"{m}.pos": float(v) for m, v in zip(MOTORS, self.q, strict=True)}
        obs.update({f"{m}.current_raw": 20.0 for m in MOTORS})
        return obs

    def send_action(self, action):
        self.q = np.array([action[f"{m}.pos"] for m in MOTORS])
        self.sent.append(self.q.copy())
        return action


class _FakePipeline:
    """Pretends the estimator sees a constant vertical TCP force ``fz`` (N): tau = J^T F."""

    def __init__(self, pin_ctx, fz):
        self.pin_ctx, self.fz = pin_ctx, fz

    def __call__(self, obs):
        from lerobot.robots.so_follower.dynamics.weigh_routine import tcp_jacobian_z

        q = np.array([obs[f"{m}.pos"] for m in MOTORS])
        _, jac = tcp_jacobian_z(q, self.pin_ctx)
        tau = jac[2] * self.fz
        out = dict(obs)
        for i, m in enumerate(MOTORS):
            out[f"{m}.estimated/tau_ext"] = float(tau[i])
        out["tcp/wrench/fz"] = self.fz
        return out


@requires_pin_urdf
def test_stroke_moves_tcp_straight_up():
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import solve_stroke_top, tcp_jacobian_z

    ctx = build_pinocchio_context("so101_follower")
    cfg = WeighRoutineConfig(stroke_height_m=0.08)
    q_top = solve_stroke_top(Q_POSE, 0.08, ctx, cfg)
    p0, _ = tcp_jacobian_z(Q_POSE, ctx)
    p1, _ = tcp_jacobian_z(q_top, ctx)
    np.testing.assert_allclose(p1 - p0, [0, 0, 0.08], atol=2e-4)
    # only shoulder_lift and elbow_flex changed
    changed = np.flatnonzero(~np.isclose(q_top, Q_POSE))
    assert set(changed) <= {1, 2}


@requires_pin_urdf
def test_routine_recovers_known_force_with_fake_robot(monkeypatch):
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context

    monkeypatch.setattr("lerobot.utils.robot_utils.precise_sleep", lambda s: None)
    ctx = build_pinocchio_context("so101_follower")
    cfg = WeighRoutineConfig(n_strokes=2, stroke_duration_s=0.5, hold_s=0.1, warmup_s=0.2, fps=30)
    robot = _FakeRobot(Q_POSE)
    routine = WeighRoutine(robot, _FakePipeline(ctx, fz=2.5), ctx, cfg)
    res = routine.run(Q_POSE)
    assert len(res.strokes) == 4
    for key in ("fz_up", "fz_down", "fz_slef_up", "fz_slef_down"):
        assert res.means[key] == pytest.approx(2.5, abs=1e-6)
    # gripper target never changes during the run
    assert {round(s[5], 6) for s in robot.sent} == {Q_POSE[5]}
    # TCP really went up then came back
    z = res.frames["tcp_z"]
    assert z.max() - z[0] == pytest.approx(cfg.stroke_height_m, abs=1e-3)
    assert z[-1] == pytest.approx(z[0], abs=1e-6)


@requires_pin_urdf
def test_stroke_out_of_reach_or_limits_raises():
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
    from lerobot.robots.so_follower.dynamics.weigh_routine import solve_stroke_top

    ctx = build_pinocchio_context("so101_follower")
    with pytest.raises(ValueError):
        solve_stroke_top(Q_POSE, 1.0, ctx, WeighRoutineConfig())
