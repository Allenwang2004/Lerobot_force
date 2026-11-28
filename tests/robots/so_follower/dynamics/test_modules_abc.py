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

"""Load-friction regression tests for SO follower dynamics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

try:
    from lerobot.robots.so_follower.dynamics import SOArmDynamicsModel
    from lerobot.robots.so_follower.dynamics.friction_calibration import (
        friction_model_uses_load_dependency,
        normalize_friction_model_name,
        resolve_friction_parameters,
        save_dynamics_calibration_payload,
    )
except ImportError as exc:
    pytest.skip(f"Required module not found: {exc}", allow_module_level=True)


@pytest.fixture
def urdf_path():
    return Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101" / "SO101" / "so101_new_calib.urdf"


@pytest.fixture
def motor_names():
    return [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]


def _load_dep_payload(motor_names: list[str]) -> dict[str, object]:
    per_motor: dict[str, object] = {}
    for motor_name in motor_names:
        per_motor[motor_name] = {
            "selected_model": "stribeck_load_dep",
            "models": {
                "stribeck_load_dep": {
                    "viscous_B": 0.12,
                    "coulomb_Fc": 0.28,
                    "epsilon": 0.03,
                    "stribeck_Fs": 0.42,
                    "stribeck_vs": 0.18,
                    "kappa": 0.65,
                    "delta": 1.4,
                }
            },
        }

    return {
        "selected_model": "stribeck_load_dep",
        "per_motor": per_motor,
    }


class TestLoadFrictionCalibration:
    def test_resolve_load_dependent_parameters_from_payload(self, tmp_path, motor_names):
        robot_id = "unit-test-load-friction"
        save_dynamics_calibration_payload(_load_dep_payload(motor_names), robot_id=robot_id, calibration_dir=tmp_path)

        params = resolve_friction_parameters(
            motor_names[0],
            robot_type="so101_follower",
            robot_id=robot_id,
            calibration_dir=tmp_path,
        )

        assert params["model_name"] == "stribeck_load_dep"
        assert friction_model_uses_load_dependency(params["model_name"])
        assert normalize_friction_model_name("model_c") == "stribeck_load_dep"
        assert params["viscous_B"] == 0.12
        assert params["coulomb_Fc"] == 0.28
        assert params["stribeck_Fs"] == 0.42
        assert params["stribeck_vs"] == 0.18
        assert params["kappa"] == 0.65
        assert params["delta"] == 1.4


class TestLoadDependentFrictionTorque:
    @pytest.mark.skipif(
        not (Path(__file__).parent.parent.parent.parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101").exists(),
        reason="SOARM101 folder not present",
    )
    def test_friction_torque_uses_load_input(self, urdf_path, motor_names, tmp_path):
        try:
            import pinocchio as pin  # noqa: F401
        except ImportError:
            pytest.skip("pinocchio not installed")

        robot_id = "unit-test-load-friction"
        save_dynamics_calibration_payload(_load_dep_payload(motor_names), robot_id=robot_id, calibration_dir=tmp_path)

        model = SOArmDynamicsModel(urdf_path)
        model.set_friction_parameters(motor_names, robot_id=robot_id, calibration_dir=tmp_path)

        dq = np.array([0.6, -0.4, 0.25, -0.8, 0.5, -0.15])
        high_load = np.full(6, 25.0)

        called: dict[str, np.ndarray] = {}

        def fake_compute_B_load_dep(dq_arg: np.ndarray, N_arg: np.ndarray) -> np.ndarray:
            called["dq"] = np.asarray(dq_arg, dtype=float).copy()
            called["N"] = np.asarray(N_arg, dtype=float).copy()
            return np.full(6, 7.0)

        model.compiler.compute_B_load_dep = fake_compute_B_load_dep  # type: ignore[method-assign]

        tau_high = model.friction_torque(dq, high_load)

        np.testing.assert_allclose(tau_high, np.full(6, 7.0))
        np.testing.assert_allclose(called["dq"], dq)
        np.testing.assert_allclose(called["N"], high_load)
