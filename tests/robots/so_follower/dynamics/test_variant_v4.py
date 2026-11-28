#!/usr/bin/env python
"""V4 variant: offline builder path and deploy-time VariantObsProcessorStep agree (N14 / N14a)."""

from __future__ import annotations

import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")

from lerobot.robots.so_follower.dynamics import variant_obs_processor as vop_module  # noqa: E402
from lerobot.robots.so_follower.dynamics.offline_recompute import (  # noqa: E402
    MOTOR_NAMES,
    build_pinocchio_context,
    build_recompute_context,
    build_variant_state,
    variant_tau_ext,
)
from lerobot.robots.so_follower.dynamics.variant_obs_processor import VariantObsProcessorStep  # noqa: E402

FPS = 30.0
ROBOT_ID = "test_arm_no_calibration"
STATE_NAMES = [f"{m}.{k}" for m in MOTOR_NAMES for k in ("pos", "vel_hw", "current_raw", "load_raw")]


def _synthetic_episode(n_frames: int = 90, seed: int = 0) -> list[dict[str, float]]:
    """Smooth joint motion with plausible raw current / load registers."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames) / FPS
    base = np.array([0.0, -30.0, 40.0, 20.0, 0.0, 10.0])
    amp = np.array([10.0, 8.0, 8.0, 10.0, 5.0, 2.0])
    frames = []
    for tk in t:
        pos = base + amp * np.sin(2 * np.pi * 0.5 * tk)
        vel = amp * 2 * np.pi * 0.5 * np.cos(2 * np.pi * 0.5 * tk)
        cur = 80 + 40 * np.abs(np.sin(tk + np.arange(6))) + rng.normal(0, 2, 6)
        load = 200 * np.sign(vel + 1e-6)
        frame = {}
        for i, m in enumerate(MOTOR_NAMES):
            frame[f"{m}.pos"] = float(pos[i])
            frame[f"{m}.vel_hw"] = float(vel[i])
            frame[f"{m}.current_raw"] = float(cur[i])
            frame[f"{m}.load_raw"] = float(load[i])
        frames.append(frame)
    return frames


def _offline_states(frames, cutoffs) -> np.ndarray:
    ctx = build_recompute_context(
        robot_id=ROBOT_ID,
        sample_hz=FPS,
        velocity_filter_cutoff_hz=cutoffs[0],
        acceleration_filter_cutoff_hz=cutoffs[1],
        current_filter_cutoff_hz=cutoffs[2],
    )
    pin_ctx = build_pinocchio_context()
    ctx.reset()
    out_states = []
    for k, fr in enumerate(frames):
        raw = {"observation.state": np.array([fr[n] for n in STATE_NAMES], dtype=np.float32)}
        out = ctx.step(raw, STATE_NAMES, t=k / FPS)
        tau_ext = variant_tau_ext(out["tau_motor"], out["tau_gravity"], out["tau_coriolis"], out["tau_friction"], "L2")
        out_states.append(build_variant_state(raw, STATE_NAMES, "V4", tau_ext, pin_ctx))
    return np.asarray(out_states)


def _deploy_states(frames, cutoffs, monkeypatch) -> np.ndarray:
    step = VariantObsProcessorStep(
        variant="V4",
        robot_id=ROBOT_ID,
        sample_hz=FPS,
        velocity_filter_cutoff_hz=cutoffs[0],
        acceleration_filter_cutoff_hz=cutoffs[1],
        current_filter_cutoff_hz=cutoffs[2],
    )
    clock = {"t": 0.0}
    monkeypatch.setattr(vop_module.time, "perf_counter", lambda: clock["t"])
    out_states = []
    for k, fr in enumerate(frames):
        clock["t"] = k / FPS
        # The processor reads float32-rounded registers, like the dataset does.
        obs = {key: float(np.float32(v)) for key, v in fr.items()}
        out_states.append(np.asarray(step.observation(obs)["observation.state"]))
    return np.asarray(out_states)


def test_v4_shape_and_layout():
    frames = _synthetic_episode(10)
    states = _offline_states(frames, (8.0, 8.0, 5.0))
    assert states.shape == (10, 15)
    assert states.dtype == np.float32
    np.testing.assert_allclose(states[:, :6], [[f[f"{m}.pos"] for m in MOTOR_NAMES] for f in frames], atol=1e-4)


def test_offline_and_deploy_v4_match(monkeypatch):
    frames = _synthetic_episode()
    cutoffs = (8.0, 8.0, 5.0)
    offline = _offline_states(frames, cutoffs)
    deploy = _deploy_states(frames, cutoffs, monkeypatch)
    np.testing.assert_allclose(deploy, offline, atol=1e-5)
    # Guard against a vacuous pass: the force part must actually carry signal.
    assert np.abs(offline[:, 9:]).max() > 1e-2


def test_mismatched_cutoffs_are_detected(monkeypatch):
    """A cutoff mismatch between builder and deploy shows up in the V4 force values.

    Velocity cutoff is used because V4 (no M·d²q term) does not depend on the
    acceleration cutoff when the load-coupling κ is zero (no Cal B).
    """
    frames = _synthetic_episode()
    offline = _offline_states(frames, (8.0, 8.0, 5.0))
    deploy = _deploy_states(frames, (5.0, 8.0, 5.0), monkeypatch)
    assert np.abs(deploy[:, 6:] - offline[:, 6:]).max() > 1e-3


def test_deploy_default_cutoffs_match_wiping_builder():
    step = VariantObsProcessorStep(variant="V0")
    assert (step.velocity_filter_cutoff_hz, step.acceleration_filter_cutoff_hz, step.current_filter_cutoff_hz) == (
        8.0,
        8.0,
        5.0,
    )


def test_v4_local_wrench_is_rotated_v2_wrench():
    """V4 and V2 share the first 9 values; the last 6 differ only by the TCP rotation."""
    frames = _synthetic_episode(30)
    ctx = build_recompute_context(robot_id=ROBOT_ID, sample_hz=FPS, acceleration_filter_cutoff_hz=8.0)
    pin_ctx = build_pinocchio_context()
    for k, fr in enumerate(frames):
        raw = {"observation.state": np.array([fr[n] for n in STATE_NAMES], dtype=np.float32)}
        out = ctx.step(raw, STATE_NAMES, t=k / FPS)
        tau_ext = variant_tau_ext(out["tau_motor"], out["tau_gravity"], out["tau_coriolis"], out["tau_friction"], "L2")
        v2 = build_variant_state(raw, STATE_NAMES, "V2", tau_ext, pin_ctx)
        v4 = build_variant_state(raw, STATE_NAMES, "V4", tau_ext, pin_ctx)
        np.testing.assert_allclose(v4[:9], v2[:9], atol=1e-6)
        q = np.deg2rad(raw["observation.state"][[STATE_NAMES.index(f"{m}.pos") for m in MOTOR_NAMES]].astype(float))
        pin.framesForwardKinematics(pin_ctx.model, pin_ctx.data, q)
        rotation = pin_ctx.data.oMf[pin_ctx.tcp_id].rotation
        np.testing.assert_allclose(rotation.T @ v2[9:12], v4[9:12], atol=1e-4)
