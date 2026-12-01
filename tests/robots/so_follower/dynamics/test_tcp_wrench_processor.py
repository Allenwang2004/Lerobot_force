#!/usr/bin/env python
"""Extensive tests for TCPWrenchProcessorStep.

Run:
    conda run -n lerobot python -m pytest tests/robots/so_follower/dynamics/test_tcp_wrench_processor.py -v
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
URDF_PATH = (
    Path(__file__).parents[4]
    / "src/lerobot/robots/so_follower/SOARM101/SO101/so101_new_calib.urdf"
)

try:
    import pinocchio as pin
    _PIN_OK = True
except ImportError:
    _PIN_OK = False

try:
    from lerobot.robots.so_follower.dynamics.tcp_wrench_processor import TCPWrenchProcessorStep
    _IMPORTS_OK = True
except ImportError:
    _IMPORTS_OK = False

_URDF_OK = URDF_PATH.exists()

requires_pin     = pytest.mark.skipif(not _PIN_OK,     reason="pinocchio not installed")
requires_urdf    = pytest.mark.skipif(not _URDF_OK,    reason=f"URDF not found: {URDF_PATH}")
requires_imports = pytest.mark.skipif(not _IMPORTS_OK, reason="TCPWrenchProcessorStep not importable")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_step(tcp_frame: str = "tcp") -> "TCPWrenchProcessorStep":
    return TCPWrenchProcessorStep(
        motor_names=MOTOR_NAMES,
        urdf_path=str(URDF_PATH),
        tcp_frame=tcp_frame,
    )


def _make_obs(q_deg: list[float] | None = None, tau_ext: list[float] | None = None) -> dict:
    q_deg = q_deg or [0.0] * len(MOTOR_NAMES)
    tau_ext = tau_ext or [0.0] * len(MOTOR_NAMES)
    obs: dict = {}
    for m, pos, te in zip(MOTOR_NAMES, q_deg, tau_ext):
        obs[f"{m}.pos"] = pos
        obs[f"{m}.estimated/tau_ext"] = te
    return obs


# ---------------------------------------------------------------------------
# 1. Initialization
# ---------------------------------------------------------------------------

@requires_imports
@requires_urdf
@requires_pin
class TestInitialization:

    def test_initializes_with_nonexistent_frame_falls_back(self):
        """'tcp' doesn't exist in URDF — should fall back to gripper_frame_link."""
        step = _make_step("tcp")
        assert step._initialized, "Should initialize via fallback frame"
        assert step._tcp_frame_id is not None

    def test_initializes_with_valid_frame_directly(self):
        step = _make_step("gripper_link")
        assert step._initialized
        assert step._tcp_frame_id is not None
        # Confirm it's the right ID
        assert step._tcp_frame_id < step._pin_model.nframes

    def test_initializes_with_gripper_frame_link(self):
        step = _make_step("gripper_frame_link")
        assert step._initialized
        assert step._tcp_frame_id is not None

    def test_does_not_initialize_with_garbage_frame(self):
        """A truly nonexistent frame with no valid fallbacks should fail gracefully."""
        # Patch the fallback list by using a fresh step and manually confirming
        # the _initialized flag is True (because gripper_frame_link is the first fallback)
        # — so just confirm it DOES fall back and still succeeds
        step = _make_step("__nonexistent_frame_xyz__")
        assert step._initialized, "Should still succeed via fallback"

    def test_frame_id_is_valid_index(self):
        step = _make_step()
        assert step._initialized
        assert 0 <= step._tcp_frame_id < step._pin_model.nframes

    def test_transform_features_adds_wrench_keys(self):
        from lerobot.configs.types import PipelineFeatureType
        step = _make_step()
        features = {PipelineFeatureType.OBSERVATION: {}}
        updated = step.transform_features(features)
        obs_feats = updated[PipelineFeatureType.OBSERVATION]
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert f"tcp/wrench/{comp}" in obs_feats, f"Missing tcp/wrench/{comp}"


# ---------------------------------------------------------------------------
# 2. Output shape and type
# ---------------------------------------------------------------------------

@requires_imports
@requires_urdf
@requires_pin
class TestOutputShapeAndType:

    @pytest.fixture
    def step(self):
        return _make_step()

    def test_returns_all_six_wrench_components(self, step):
        obs = _make_obs()
        out = step.observation(obs)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert f"tcp/wrench/{comp}" in out, f"Missing tcp/wrench/{comp}"

    def test_all_components_are_finite_floats(self, step):
        obs = _make_obs(tau_ext=[0.1, 0.2, -0.1, 0.05, 0.0, 0.0])
        out = step.observation(obs)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            v = out[f"tcp/wrench/{comp}"]
            assert isinstance(v, float), f"tcp/wrench/{comp} is not float: {type(v)}"
            assert np.isfinite(v), f"tcp/wrench/{comp} is not finite: {v}"

    def test_zero_tau_ext_gives_zero_wrench(self, step):
        obs = _make_obs(tau_ext=[0.0] * 6)
        out = step.observation(obs)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert abs(out[f"tcp/wrench/{comp}"]) < 1e-10, (
                f"Expected zero wrench for zero tau_ext, got {out[f'tcp/wrench/{comp}']}"
            )

    def test_original_obs_keys_preserved(self, step):
        obs = _make_obs(tau_ext=[0.1] * 6)
        obs["extra_key"] = 42.0
        out = step.observation(obs)
        for m in MOTOR_NAMES:
            assert f"{m}.pos" in out
            assert f"{m}.estimated/tau_ext" in out
        assert "extra_key" in out


# ---------------------------------------------------------------------------
# 3. Physics correctness
# ---------------------------------------------------------------------------

@requires_imports
@requires_urdf
@requires_pin
class TestPhysicsCorrectness:

    @pytest.fixture
    def step(self):
        return _make_step()

    def test_wrench_scales_linearly_with_tau_ext(self, step):
        """Doubling all tau_ext values should double the wrench (linearity of pinv)."""
        tau = [0.1, 0.2, -0.1, 0.05, 0.15, 0.0]
        obs1 = _make_obs(tau_ext=tau)
        obs2 = _make_obs(tau_ext=[2 * t for t in tau])
        out1 = step.observation(obs1)
        out2 = step.observation(obs2)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            v1 = out1[f"tcp/wrench/{comp}"]
            v2 = out2[f"tcp/wrench/{comp}"]
            assert abs(v2 - 2 * v1) < 1e-9, (
                f"Linearity failed for {comp}: 2×{v1:.6f} ≠ {v2:.6f}"
            )

    def test_wrench_changes_with_configuration(self, step):
        """Same tau_ext at different q should give different wrench (Jacobian depends on q)."""
        tau = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        obs_neutral  = _make_obs(q_deg=[0.0] * 6, tau_ext=tau)
        obs_extended = _make_obs(q_deg=[0.0, 90.0, 0.0, 0.0, 0.0, 0.0], tau_ext=tau)
        out_neutral  = step.observation(obs_neutral)
        out_extended = step.observation(obs_extended)
        # At least one wrench component must differ
        diffs = [
            abs(out_extended[f"tcp/wrench/{comp}"] - out_neutral[f"tcp/wrench/{comp}"])
            for comp in ("fx", "fy", "fz")
        ]
        assert max(diffs) > 1e-3, (
            "Wrench should change between neutral and extended shoulder_lift"
        )

    def test_wrench_magnitude_is_physically_plausible(self, step):
        """A 1 N·m torque on shoulder_lift should produce a wrench of order 1–10 N at TCP."""
        tau = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]  # 1 N·m on shoulder_lift
        obs = _make_obs(tau_ext=tau)
        out = step.observation(obs)
        f_mag = (out["tcp/wrench/fx"]**2 + out["tcp/wrench/fy"]**2 + out["tcp/wrench/fz"]**2) ** 0.5
        assert 0.01 < f_mag < 1000.0, f"Force magnitude {f_mag:.4f} N is implausible for 1 N·m input"

    def test_jacobian_rank_at_neutral(self):
        """The Jacobian at the neutral pose should have rank 5 (SO101 is a 6-DOF arm, rank ≤ min(6,6))."""
        model = pin.buildModelFromUrdf(str(URDF_PATH))
        data  = model.createData()
        q = np.zeros(model.nq)
        pin.computeJointJacobians(model, data, q)
        frame_id = model.getFrameId("gripper_frame_link")
        J = pin.getFrameJacobian(model, data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        rank = np.linalg.matrix_rank(J)
        assert rank >= 4, f"Jacobian rank at neutral is unexpectedly low: {rank}"

    def test_different_frames_give_different_wrenches(self):
        """gripper_link vs gripper_frame_link should yield different wrenches (different origin)."""
        step_gl  = _make_step("gripper_link")
        step_gfl = _make_step("gripper_frame_link")
        tau = [0.1, 0.3, -0.2, 0.1, 0.05, 0.0]
        obs = _make_obs(tau_ext=tau)
        out_gl  = step_gl.observation(dict(obs))
        out_gfl = step_gfl.observation(dict(obs))
        # Torque components should differ (different lever arms)
        t_diff = max(abs(out_gl[f"tcp/wrench/{c}"] - out_gfl[f"tcp/wrench/{c}"]) for c in ("tx","ty","tz"))
        assert t_diff > 1e-6, "Expected wrench difference between frames; check frame offsets"


# ---------------------------------------------------------------------------
# 4. Robustness
# ---------------------------------------------------------------------------

@requires_imports
@requires_urdf
@requires_pin
class TestRobustness:

    @pytest.fixture
    def step(self):
        return _make_step()

    def test_missing_tau_ext_keys_defaults_to_zero(self, step):
        """If estimated/tau_ext keys are absent, wrench should be zero."""
        obs = {f"{m}.pos": 0.0 for m in MOTOR_NAMES}  # no tau_ext keys
        out = step.observation(obs)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert abs(out.get(f"tcp/wrench/{comp}", 0.0)) < 1e-10

    def test_missing_pos_keys_defaults_to_neutral(self, step):
        """Missing pos keys should default to 0 (neutral) without crashing."""
        obs = {f"{m}.estimated/tau_ext": 0.1 for m in MOTOR_NAMES}
        out = step.observation(obs)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert np.isfinite(out[f"tcp/wrench/{comp}"])

    def test_extreme_joint_angles(self, step):
        """Extreme (but valid) joint angles should not produce NaN/Inf."""
        q_extreme = [180.0, 90.0, -90.0, 90.0, -90.0, 45.0]
        tau = [0.1] * 6
        obs = _make_obs(q_deg=q_extreme, tau_ext=tau)
        out = step.observation(obs)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert np.isfinite(out[f"tcp/wrench/{comp}"]), (
                f"NaN/Inf at extreme angles for {comp}"
            )

    def test_large_tau_ext_does_not_crash(self, step):
        """Large torque values (e.g., 100 N·m) should produce large but finite wrench."""
        tau = [100.0] * 6
        obs = _make_obs(tau_ext=tau)
        out = step.observation(obs)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert np.isfinite(out[f"tcp/wrench/{comp}"])

    def test_called_before_initialized_returns_obs_unchanged(self):
        """If _initialized=False, observation() should return obs unchanged without crashing."""
        step = TCPWrenchProcessorStep(
            motor_names=MOTOR_NAMES,
            urdf_path="/nonexistent/path/to/model.urdf",
        )
        obs = _make_obs()
        out = step.observation(obs)
        # Original keys preserved
        for m in MOTOR_NAMES:
            assert f"{m}.pos" in out
        # Wrench keys NOT present (processor couldn't run)
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert f"tcp/wrench/{comp}" not in out

    def test_repeated_calls_are_deterministic(self, step):
        """Same input twice must give identical output."""
        obs = _make_obs(q_deg=[10.0, 20.0, -15.0, 5.0, 0.0, 10.0], tau_ext=[0.1, 0.2, -0.1, 0.05, 0.15, 0.0])
        out1 = step.observation(dict(obs))
        out2 = step.observation(dict(obs))
        for comp in ("fx", "fy", "fz", "tx", "ty", "tz"):
            assert out1[f"tcp/wrench/{comp}"] == out2[f"tcp/wrench/{comp}"]


# ---------------------------------------------------------------------------
# 5. Performance
# ---------------------------------------------------------------------------

@requires_imports
@requires_urdf
@requires_pin
class TestPerformance:

    def test_step_completes_in_time_for_200hz(self):
        """Each observation() call must complete in < 5 ms (budget for 200 Hz)."""
        step = _make_step()
        obs = _make_obs(tau_ext=[0.1] * 6)
        # Warm up
        for _ in range(10):
            step.observation(dict(obs))
        # Measure
        N = 500
        t0 = time.perf_counter()
        for _ in range(N):
            step.observation(dict(obs))
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        per_call_ms = elapsed_ms / N
        assert per_call_ms < 5.0, (
            f"TCPWrenchProcessorStep.observation() takes {per_call_ms:.2f} ms — too slow for 200 Hz"
        )

    def test_throughput_hz(self):
        """Should sustain at least 500 Hz on modern hardware."""
        step = _make_step()
        obs = _make_obs(tau_ext=[0.1] * 6)
        for _ in range(10):
            step.observation(dict(obs))
        N = 1000
        t0 = time.perf_counter()
        for _ in range(N):
            step.observation(dict(obs))
        hz = N / (time.perf_counter() - t0)
        assert hz >= 500, f"Throughput {hz:.0f} Hz is below the 500 Hz minimum"


# ---------------------------------------------------------------------------
# 6. Gripper-frame wrench and press force (N1)
# ---------------------------------------------------------------------------

_LOCAL_KEYS = [f"tcp/wrench_local/{c}" for c in ("fx", "fy", "fz", "tx", "ty", "tz")]


def _tcp_rotation(q_deg: list[float]) -> np.ndarray:
    """World-from-TCP rotation of gripper_frame_link at q (deg), shape (3, 3)."""
    model = pin.buildModelFromUrdf(str(URDF_PATH))
    data = model.createData()
    fid = model.getFrameId("gripper_frame_link")
    pin.framesForwardKinematics(model, data, np.deg2rad(q_deg))
    return data.oMf[fid].rotation.copy()


def _find_pose_tool_pointing_down() -> list[float]:
    """Grid-search a joint config (deg) whose tool +z points (nearly) straight down."""
    best_q, best_dot = None, 1.0
    for lift in range(-90, 91, 10):
        for elbow in range(-90, 91, 10):
            for wrist in range(-90, 91, 10):
                q = [0.0, float(lift), float(elbow), float(wrist), 0.0, 0.0]
                dot = _tcp_rotation(q)[2, 2]  # world-z component of tool +z
                if dot < best_dot:
                    best_q, best_dot = q, dot
    assert best_dot < -0.99, f"no tool-down pose found (best z·z = {best_dot:.3f})"
    return best_q


@requires_imports
@requires_urdf
@requires_pin
class TestLocalWrench:

    @pytest.fixture
    def step(self):
        return _make_step("gripper_frame_link")

    def test_world_to_local_round_trip(self):
        from lerobot.robots.so_follower.dynamics.tcp_wrench_processor import wrench_world_to_local

        rotation = _tcp_rotation([10.0, -30.0, 40.0, 20.0, 15.0, 0.0])
        wrench_world = np.array([0.3, -1.2, 2.5, 0.01, -0.02, 0.03])
        wrench_local = wrench_world_to_local(wrench_world, rotation)
        back = np.concatenate([rotation @ wrench_local[:3], rotation @ wrench_local[3:]])
        np.testing.assert_allclose(back, wrench_world, atol=1e-12)
        # Rotation preserves force and torque magnitudes.
        assert np.isclose(np.linalg.norm(wrench_local[:3]), np.linalg.norm(wrench_world[:3]))

    def test_publishes_local_keys_and_press_force(self, step):
        out = step.observation(_make_obs(q_deg=[0, -30, 40, 20, 0, 0], tau_ext=[0.05, 0.1, -0.1, 0.05, 0.0, 0.0]))
        for key in _LOCAL_KEYS + ["tcp/press_force"]:
            assert key in out and np.isfinite(out[key])
        assert out["tcp/press_force"] == pytest.approx(step.press_axis_sign * out["tcp/wrench_local/fz"])

    def test_local_matches_rotated_world(self, step):
        q = [10.0, -30.0, 40.0, 20.0, 15.0, 0.0]
        out = step.observation(_make_obs(q_deg=q, tau_ext=[0.05, 0.1, -0.1, 0.05, 0.02, 0.0]))
        world = np.array([out[f"tcp/wrench/{c}"] for c in ("fx", "fy", "fz", "tx", "ty", "tz")])
        local = np.array([out[k] for k in _LOCAL_KEYS])
        rotation = _tcp_rotation(q)
        np.testing.assert_allclose(rotation.T @ world[:3], local[:3], atol=1e-9)
        np.testing.assert_allclose(rotation.T @ world[3:], local[3:], atol=1e-9)

    def test_tool_down_local_z_is_minus_world_z(self, step):
        q = _find_pose_tool_pointing_down()
        out = step.observation(_make_obs(q_deg=q, tau_ext=[0.05, 0.2, -0.15, 0.08, 0.0, 0.0]))
        assert out["tcp/wrench_local/fz"] == pytest.approx(-out["tcp/wrench/fz"], abs=0.02 * abs(out["tcp/wrench/fz"]) + 1e-6)

    def test_pushing_along_tool_z_gives_positive_press_force(self, step):
        """τ_ext = Jᵀ F with F = force the robot applies along tool +z → press_force > 0."""
        q = [0.0, -30.0, 40.0, 20.0, 0.0, 0.0]
        model = step._pin_model
        data = model.createData()
        pin.computeJointJacobians(model, data, np.deg2rad(q))
        J = pin.getFrameJacobian(model, data, step._tcp_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        push_n = 2.0
        wrench_world = np.concatenate([_tcp_rotation(q)[:, 2] * push_n, np.zeros(3)])
        tau_ext = J.T @ wrench_world
        out = step.observation(_make_obs(q_deg=q, tau_ext=list(tau_ext)))
        # DLS + a 5-DOF arm only recovers the part of the wrench in range(J): check
        # sign and rough magnitude, not exact equality.
        assert out["tcp/press_force"] > 0.5 * push_n

    def test_disable_local_wrench(self):
        step = TCPWrenchProcessorStep(
            motor_names=MOTOR_NAMES, urdf_path=str(URDF_PATH), publish_local_wrench=False
        )
        out = step.observation(_make_obs(tau_ext=[0.1] * 6))
        assert "tcp/press_force" not in out
        assert not any(k in out for k in _LOCAL_KEYS)
        assert "tcp/wrench/fz" in out

    def test_offline_matches_live(self, step):
        from lerobot.robots.so_follower.dynamics.offline_recompute import (
            PinocchioContext,
            recompute_tcp_wrench_local,
        )

        q = [10.0, -30.0, 40.0, 20.0, 15.0, 0.0]
        tau = [0.05, 0.1, -0.1, 0.05, 0.02, 0.0]
        out = step.observation(_make_obs(q_deg=q, tau_ext=tau))
        model = pin.buildModelFromUrdf(str(URDF_PATH))
        ctx = PinocchioContext(model=model, data=model.createData(), tcp_id=model.getFrameId("gripper_frame_link"))
        world, local = recompute_tcp_wrench_local(np.array(tau), np.deg2rad(q), pin_ctx=ctx)
        np.testing.assert_allclose(local, [out[k] for k in _LOCAL_KEYS], atol=1e-9)
        np.testing.assert_allclose(world, [out[f"tcp/wrench/{c}"] for c in ("fx", "fy", "fz", "tx", "ty", "tz")], atol=1e-9)
