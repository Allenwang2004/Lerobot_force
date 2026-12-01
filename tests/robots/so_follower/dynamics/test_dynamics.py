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
Comprehensive unit tests for SO arm dynamics module.

Tests cover:
- URDF loading and kinematics extraction
- Dynamics computation (M, G, C matrices)
- Torque estimation
- Calibration adapter functionality
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Note: These imports assume the tests are run from the repo root
# or that lerobot is installed
try:
    from lerobot.robots.so_follower.dynamics import (
        SOArmDynamicsModel,
        STS3215_CURRENT_RAW_TO_mA,
        STS3215_TORQUE_CONSTANT_mNm_PER_A,
        TorqueEstimator,
        URDFLoader,
    )
    from lerobot.robots.so_follower.dynamics.motor_parameters import get_torque_direction
except ImportError as e:
    pytest.skip(f"Required module not found: {e}", allow_module_level=True)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def urdf_path():
    """Provide path to SO101 URDF."""
    return Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101" / "SO101" / "so101_new_calib.urdf"


@pytest.fixture
def base_dir(urdf_path):
    """Provide base directory for URDF resolution."""
    return urdf_path.parent


@pytest.fixture
def motor_names():
    """Provide standard SO101 motor names."""
    return [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]


# ============================================================================
# Test URDFLoader
# ============================================================================


class TestURDFLoader:
    """Tests for URDF loading and kinematics extraction."""

    def test_urdf_load_exists(self, urdf_path):
        """Test that SO101 URDF file exists."""
        assert urdf_path.exists(), f"URDF not found at {urdf_path}"

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_urdf_loader_init(self, urdf_path):
        """Test URDFLoader initialization."""
        loader = URDFLoader(urdf_path)
        assert loader.urdf_path == urdf_path
        assert loader.base_dir == urdf_path.parent

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_urdf_loader_load(self, urdf_path):
        """Test URDF loading with Pinocchio."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        loader = URDFLoader(urdf_path)
        model, data = loader.load()

        # Check model properties
        assert model.nq == 6, f"Expected 6 DOF, got {model.nq}"
        assert model.nv == 6, f"Expected 6 velocities, got {model.nv}"

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_get_joint_names(self, urdf_path, motor_names):
        """Test extraction of joint names."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        loader = URDFLoader(urdf_path)
        joint_names = loader.get_joint_names()

        assert len(joint_names) == len(motor_names), f"Expected {len(motor_names)} joints, got {len(joint_names)}"


# ============================================================================
# Test SOArmDynamicsModel
# ============================================================================


class TestSOArmDynamicsModel:
    """Tests for dynamics computation."""

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_dynamics_model_init(self, urdf_path):
        """Test SOArmDynamicsModel initialization."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        assert model.model.nq == 6
        assert model.robot_type == "so101_follower"

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_compute_inertia_matrix(self, urdf_path):
        """Test inertia matrix computation."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        q = np.zeros(6)

        M = model.inertia(q)

        # Check shape
        assert M.shape == (6, 6), f"Expected (6, 6) inertia matrix, got {M.shape}"

        # Check symmetry
        assert np.allclose(M, M.T), "Inertia matrix should be symmetric"

        # Check positive definiteness (check eigenvalues)
        eigs = np.linalg.eigvalsh(M)
        assert np.all(eigs > 0), f"Inertia matrix should be positive definite; min eigenvalue: {eigs[0]}"

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_compute_gravity_vector(self, urdf_path):
        """Test gravity vector computation."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        q = np.zeros(6)

        G = model.gravity(q)

        # Check shape
        assert G.shape == (6,), f"Expected (6,) gravity vector, got {G.shape}"

        # At zero configuration (neutral), gravity should be mostly downward
        # This is a rough check since the exact value depends on the URDF
        assert np.linalg.norm(G) > 0, "Gravity vector should be non-zero"

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_compute_coriolis_term(self, urdf_path):
        """Test Coriolis/centrifugal term computation."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        q = np.zeros(6)
        dq = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

        C_dq = model.coriolis(q, dq)

        # Check shape
        assert C_dq.shape == (6,), f"Expected (6,) coriolis term, got {C_dq.shape}"

        # At zero velocity, Coriolis should be zero
        dq_zero = np.zeros(6)
        C_dq_zero = model.coriolis(q, dq_zero)
        assert np.allclose(C_dq_zero, 0, atol=1e-6), "Coriolis should be zero at zero velocity"


# ============================================================================
# Test TorqueEstimator
# ============================================================================


class TestTorqueEstimator:
    """Tests for torque estimation."""

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_torque_estimator_init(self, urdf_path, motor_names):
        """Test TorqueEstimator initialization."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        estimator = TorqueEstimator(model, motor_names)

        assert len(estimator.motor_names) == 6
        assert estimator.motor_names == motor_names

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_convert_current_to_torque(self, urdf_path, motor_names):
        """Test current to torque conversion."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        estimator = TorqueEstimator(model, motor_names)

        # Test with 1A current on shoulder_lift
        i_motor_raw = np.array([0, 100, 0, 0, 0, 0])  # 100 raw units ≈ 0.65A
        tau_motor = estimator.convert_current_to_torque(i_motor_raw)

        assert tau_motor.shape == (6,)
        expected_sign = get_torque_direction("shoulder_lift", estimator.dynamics_model.robot_type)
        assert tau_motor[1] * expected_sign > 0, "Shoulder lift torque should match the configured torque direction"

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_estimate_torque_gravity_only(self, urdf_path, motor_names):
        """Test torque estimation with gravity compensation only."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        estimator = TorqueEstimator(model, motor_names)

        q = np.zeros(6)
        i_motor_raw = np.zeros(6)

        # With zero current and zero velocity, estimated torque should mainly be gravity
        tau_est = estimator.estimate_torque_with_gravity_only(q, i_motor_raw)

        assert tau_est.shape == (6,)

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_estimate_torque_with_velocity(self, urdf_path, motor_names):
        """Test torque estimation with velocity (damping term)."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        estimator = TorqueEstimator(model, motor_names)

        q = np.zeros(6)
        dq = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        i_motor_raw = np.zeros(6)

        tau_est = estimator.estimate_torque(q, dq, i_motor_raw)

        assert tau_est.shape == (6,)

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_zero_friction_without_calibration(self, urdf_path, motor_names):
        """Test that friction defaults to zero when no calibration is provided."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        model = SOArmDynamicsModel(urdf_path)
        estimator = TorqueEstimator(model, motor_names)

        dq = np.array([0.25, -0.5, 0.1, 0.0, 0.2, -0.3])

        tau_friction = estimator.estimate_friction_torque(dq)

        assert tau_friction.shape == (6,)
        assert np.allclose(tau_friction, 0.0)


# ============================================================================
# Test Calibration Adapter
# ============================================================================


    # Calibration adapter tests removed (calibration_adapter module deleted)


# ============================================================================
# Integration Test
# ============================================================================


class TestIntegration:
    """Integration tests combining multiple components."""

    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present"
    )
    def test_full_pipeline(self, urdf_path, motor_names):
        """Test full dynamics + estimation pipeline."""
        try:
            import pinocchio as pin
        except ImportError:
            pytest.skip("pinocchio not installed")

        # 1. Load dynamics model
        model = SOArmDynamicsModel(urdf_path, robot_type="so101_follower")

        # 2. Create estimator
        estimator = TorqueEstimator(model, motor_names)

        # Calibration adapter removed; skip applying calibration

        # 5. Test estimation
        q = np.zeros(6)
        dq = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
        i_motor_raw = np.array([50, 100, 50, 0, 0, 0])

        tau_est = estimator.estimate_torque(q, dq, i_motor_raw)

        assert tau_est.shape == (6,)
        assert np.all(np.isfinite(tau_est)), "Estimated torques should be finite"

        print(f"✅ Full pipeline test passed!")
        print(f"   Estimated torques: {tau_est}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
