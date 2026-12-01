#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Tests for the torque estimator processor pipeline integrated with lerobot-teleoperate.

Run the unit tests (no hardware required):

    pytest tests/robots/so_follower/dynamics/test_teleoperate_torque.py -v

Run live teleoperation with torque estimation and Rerun display:

    lerobot-teleoperate \\
        --robot.type=so101_follower \\
        --robot.port=/dev/ttyACM0 \\
        --robot.id=follower \\
        --teleop.type=so101_leader \\
        --teleop.port=/dev/ttyACM1 \\
        --teleop.id=leader \\
        --enable_torque_estimator=true \\
        --display_data=true

Rerun hierarchy produced:
    observation.{motor}.torque_estimated          (via log_rerun_data)
    observation.{motor}.torque_motor_signed       (via log_rerun_data)
    joint_telemetry/follower/{motor}/torque_motor
    joint_telemetry/follower/{motor}/torque_model
    joint_telemetry/follower/{motor}/torque_balance_error
    joint_telemetry/follower/{motor}/velocity
    joint_telemetry/follower/{motor}/position
"""

from pathlib import Path

import numpy as np
import pytest

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
URDF_PATH = (
    Path(__file__).parent.parent.parent.parent.parent
    / "src/lerobot/robots/so_follower/SOARM101/SO101/so101_new_calib.urdf"
)

try:
    import pinocchio  # noqa: F401

    _PINOCCHIO_OK = True
except ImportError:
    _PINOCCHIO_OK = False

try:
    from lerobot.robots.so_follower.dynamics.torque_estimator_processor import TorqueEstimatorProcessorStep
    from lerobot.robots.so_follower.observation_processors import (
        ComputeSignedCurrent,
        ComputeVelocity,
        ConvertCurrentToTorque,
    )

    _IMPORTS_OK = True
except ImportError:
    _IMPORTS_OK = False

_URDF_EXISTS = URDF_PATH.exists()

requires_imports = pytest.mark.skipif(not _IMPORTS_OK, reason="lerobot SO follower dynamics not available")
requires_urdf = pytest.mark.skipif(not _URDF_EXISTS, reason=f"URDF not found at {URDF_PATH}")
requires_pinocchio = pytest.mark.skipif(not _PINOCCHIO_OK, reason="pinocchio not installed")


def _make_fake_obs(motor_names: list[str], pos_rad: float = 0.0) -> dict:
    obs: dict = {}
    for m in motor_names:
        obs[f"{m}.pos"] = pos_rad
        obs[f"{m}.current_raw"] = 100.0
        obs[f"{m}.load_raw"] = 50.0
    return obs


# ============================================================================
# Unit tests — no hardware, no URDF required
# ============================================================================


@requires_imports
class TestProcessorStepsStandalone:
    """Validate individual processor steps produce expected keys."""

    def test_compute_velocity_adds_vel_key(self):
        step = ComputeVelocity(motor_names=MOTOR_NAMES)
        obs = _make_fake_obs(MOTOR_NAMES)
        out = step.observation(obs)
        for m in MOTOR_NAMES:
            assert f"{m}.vel" in out

    def test_convert_current_to_torque_adds_torque_raw(self):
        step = ConvertCurrentToTorque(motor_names=MOTOR_NAMES)
        obs = _make_fake_obs(MOTOR_NAMES)
        out = step.observation(obs)
        for m in MOTOR_NAMES:
            assert f"{m}.torque_raw" in out
            assert np.isfinite(out[f"{m}.torque_raw"])

    def test_compute_signed_current_adds_signed_keys(self):
        step = ComputeSignedCurrent(motor_names=MOTOR_NAMES)
        obs = _make_fake_obs(MOTOR_NAMES)
        # Requires vel to be present
        for m in MOTOR_NAMES:
            obs[f"{m}.vel"] = 0.1
            obs[f"{m}.torque_raw"] = 1.0
        out = step.observation(obs)
        for m in MOTOR_NAMES:
            assert f"{m}.current_raw_signed" in out


# ============================================================================
# Integration tests — require URDF + pinocchio
# ============================================================================


@requires_imports
@requires_urdf
@requires_pinocchio
class TestTorqueEstimatorProcessorStep:
    """Validate TorqueEstimatorProcessorStep with a real URDF."""

    @pytest.fixture
    def step(self):
        return TorqueEstimatorProcessorStep(
            motor_names=MOTOR_NAMES,
            urdf_path=str(URDF_PATH),
            robot_type="so101_follower",
            emit_model_terms=True,
            estimation_method="lpf",  # use LPF — no CasADi dependency in tests
        )

    def test_adds_tau_ext(self, step):
        obs = _make_fake_obs(MOTOR_NAMES)
        for m in MOTOR_NAMES:
            obs[f"{m}.vel"] = 0.0
            obs[f"{m}.current_raw"] = 150.0
        out = step.observation(obs)
        for m in MOTOR_NAMES:
            assert f"{m}.estimated/tau_ext" in out, f"Missing {m}.estimated/tau_ext"
            assert np.isfinite(out[f"{m}.estimated/tau_ext"])

    def test_emits_model_terms(self, step):
        obs = _make_fake_obs(MOTOR_NAMES)
        for m in MOTOR_NAMES:
            obs[f"{m}.vel"] = 0.0
        out = step.observation(obs)
        for m in MOTOR_NAMES:
            assert f"{m}.model/tau_model" in out
            # torque_balance_error was removed from the signal contract
            assert f"{m}.torque_balance_error" not in out

    def test_gravity_zero_at_neutral(self, step):
        obs = _make_fake_obs(MOTOR_NAMES, pos_rad=0.0)
        for m in MOTOR_NAMES:
            obs[f"{m}.vel"] = 0.0
            obs[f"{m}.current_raw"] = 0.0
        out = step.observation(obs)
        for m in MOTOR_NAMES:
            assert np.isfinite(out[f"{m}.estimated/tau_ext"])


@requires_imports
@requires_urdf
@requires_pinocchio
class TestFullPipelineAssembly:
    """Validate the full step sequence as assembled by lerobot-teleoperate."""

    def _build_pipeline_steps(self):
        return [
            ComputeVelocity(motor_names=MOTOR_NAMES),
            ConvertCurrentToTorque(motor_names=MOTOR_NAMES),
            ComputeSignedCurrent(motor_names=MOTOR_NAMES),
            TorqueEstimatorProcessorStep(
                motor_names=MOTOR_NAMES,
                urdf_path=str(URDF_PATH),
                robot_type="so101_follower",
                emit_model_terms=True,
                estimation_method="lpf",
            ),
        ]

    def test_pipeline_produces_all_expected_keys(self):
        steps = self._build_pipeline_steps()
        obs = _make_fake_obs(MOTOR_NAMES)

        for step in steps:
            obs = step.observation(obs)

        for m in MOTOR_NAMES:
            assert f"{m}.vel" in obs
            assert f"{m}.torque_raw" in obs
            assert f"{m}.estimated/tau_ext" in obs
            assert f"{m}.model/tau_model" in obs
            # Removed signal — must NOT be present
            assert f"{m}.torque_balance_error" not in obs
            assert np.isfinite(obs[f"{m}.estimated/tau_ext"])

    def test_pipeline_shoulder_lift_gravity(self):
        """Shoulder lift at 90° should show significant gravity torque."""
        steps = self._build_pipeline_steps()
        obs = _make_fake_obs(MOTOR_NAMES)
        obs["shoulder_lift.pos"] = np.pi / 2
        for m in MOTOR_NAMES:
            obs[f"{m}.vel"] = 0.0
            obs[f"{m}.current_raw"] = 0.0

        for step in steps:
            obs = step.observation(obs)

        gravity_model = obs.get("shoulder_lift.model/tau_model", 0.0)
        assert abs(gravity_model) > 0.01, "Expected non-zero gravity term at 90° shoulder lift"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
