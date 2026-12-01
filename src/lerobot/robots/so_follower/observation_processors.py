#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
Observation processor steps for SO follower robots.

These processors compute derived quantities from raw sensor data:
- ComputeVelocity: Position delta → joint velocity
- LowPassObservation: Exponential smoothing for noisy scalar observations
- ConvertCurrentToTorque: Motor current × gear ratio → torque magnitude (unsigned)
- ComputeSignedCurrent: Infer sign from velocity/load, create signed variants

Hardware frame and URDF frame (so101_new_calib.urdf) are identical — no frame conversion needed.
Physics-informed torque estimation is handled by TorqueEstimatorProcessorStep in the dynamics sub-package.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    EnvTransition,
    ObservationProcessorStep,
    ProcessorStepRegistry,
    RobotObservation,
    TransitionKey,
)
from lerobot.robots.so_follower.dynamics.motor_parameters import infer_motor_torque_sign
from lerobot.robots.so_follower.dynamics.signal_filters import SignalFilter


@ProcessorStepRegistry.register("compute_velocity")
@dataclass
class ComputeVelocity(ObservationProcessorStep):
    """
    Compute joint velocity from position delta between frames.
    
    For each motor, computes: vel = (pos_current - pos_prev) / dt
    """

    motor_names: list[str]
    _prev_pos: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _prev_time: float = field(default=0.0, init=False, repr=False)

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Add velocity features for each motor."""
        obs_features = features.get(PipelineFeatureType.OBSERVATION, {})
        for motor in self.motor_names:
            vel_key = f"{motor}.vel"
            if vel_key not in obs_features:
                obs_features[vel_key] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        now = time.perf_counter()

        for motor in self.motor_names:
            pos_key = f"{motor}.pos"
            vel_key = f"{motor}.vel"

            if motor not in self._prev_pos:
                obs[vel_key] = 0.0
            else:
                dt = max(now - self._prev_time, 1e-6)
                obs[vel_key] = (float(obs[pos_key]) - self._prev_pos[motor]) / dt

            self._prev_pos[motor] = float(obs[pos_key])

        self._prev_time = now
        return obs



@ProcessorStepRegistry.register("low_pass_observation")
@dataclass
class LowPassObservation(ObservationProcessorStep):
    """
    Exponential low-pass filter for scalar observation keys.

    By default this is intended for noisy motor telemetry such as current and
    velocity. It can either write filtered values to new keys or overwrite the
    source keys in-place.

    For each selected key, computes:
        y_t = y_(t-1) + alpha * (x_t - y_(t-1))

    where alpha is derived from the cutoff frequency and the elapsed time.
    """

    motor_names: list[str]
    source_suffixes: list[str] = field(default_factory=lambda: ["vel", "current_raw"])
    cutoff_hz: float = 30.0
    write_back: bool = False
    output_suffix: str = "_lp"
    _filters: dict[str, SignalFilter] = field(default_factory=dict, init=False, repr=False)

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Add filtered features for each selected observation key."""
        if self.write_back:
            return features

        obs_features = features.get(PipelineFeatureType.OBSERVATION, {})
        for motor in self.motor_names:
            for suffix in self.source_suffixes:
                source_key = f"{motor}.{suffix}"
                output_key = f"{source_key}{self.output_suffix}"
                if source_key in obs_features and output_key not in obs_features:
                    obs_features[output_key] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        now = time.perf_counter()

        for motor in self.motor_names:
            for suffix in self.source_suffixes:
                source_key = f"{motor}.{suffix}"
                if source_key not in obs:
                    raise KeyError(f"Missing observation key: {source_key}")

                if source_key not in self._filters:
                    self._filters[source_key] = SignalFilter(n_signals=1, cutoff_hz=self.cutoff_hz)

                raw = np.array([float(obs[source_key])])
                filtered_value = float(self._filters[source_key].step(raw, now)[0])

                if self.write_back:
                    obs[source_key] = filtered_value
                else:
                    obs[f"{source_key}{self.output_suffix}"] = filtered_value

        return obs


@ProcessorStepRegistry.register("complementary_velocity")
@dataclass
class ComplementaryVelocity(ObservationProcessorStep):
    """
    Minimal complementary velocity processor used by replay and tests.

    Reads `{motor}.vel` (produced by `ComputeVelocity`) and applies a causal
    low-pass (`SignalFilter`) per-joint. The filtered value overwrites
    `{motor}.vel` so downstream steps can consume a smoothed velocity.
    """

    motor_names: list[str]
    cutoff_hz: float = 5.0
    _filters: dict[str, SignalFilter] = field(default_factory=dict, init=False, repr=False)

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        # Ensure vel feature exists (ComputeVelocity normally adds it).
        obs_features = features.get(PipelineFeatureType.OBSERVATION, {})
        for motor in self.motor_names:
            key = f"{motor}.vel"
            if key not in obs_features:
                obs_features[key] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        now = time.perf_counter()
        for motor in self.motor_names:
            key = f"{motor}.vel"
            if key not in obs:
                obs[key] = 0.0
            if key not in self._filters:
                self._filters[key] = SignalFilter(n_signals=1, cutoff_hz=self.cutoff_hz)
            raw = np.array([float(obs[key])])
            filtered = float(self._filters[key].step(raw, now)[0])
            obs[key] = filtered
        return obs


@ProcessorStepRegistry.register("convert_current_to_torque")
@dataclass
class ConvertCurrentToTorque(ObservationProcessorStep):
    """
    Convert raw motor current to unsigned torque magnitude in HW frame.

    Formula: torque_mNm = (current_raw * current_raw_to_ma / 1000) * torque_constant * gear_ratio

    Output fields added:
    - {motor}.torque_raw: Unsigned torque magnitude in mNm (HW frame, no sign applied)

    Sign is applied separately by ComputeSignedCurrent using load_raw or velocity direction.
    Frame conversion (HW → URDF) is handled by TorqueEstimatorProcessorStep.
    """

    motor_names: list[str]
    current_raw_to_ma: float = 6.5  # Feetech STS3215: raw units → mA
    torque_constant_mNm_per_A: float = 31.8  # Feetech STS3215: mNm/A
    gear_ratios: dict[str, float] = field(default_factory=dict)

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Add torque_raw features for each motor."""
        obs_features = features.get(PipelineFeatureType.OBSERVATION, {})
        for motor in self.motor_names:
            torque_key = f"{motor}.torque_raw"
            if torque_key not in obs_features:
                obs_features[torque_key] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        for motor in self.motor_names:
            current_raw = float(obs[f"{motor}.current_raw"])
            current_ma = current_raw * self.current_raw_to_ma
            current_a = current_ma / 1000.0

            gear_ratio = self.gear_ratios.get(motor, 345.0)
            torque = current_a * self.torque_constant_mNm_per_A * gear_ratio

            obs[f"{motor}.torque_raw"] = torque

        return obs


@ProcessorStepRegistry.register("compute_signed_current")
@dataclass
class ComputeSignedCurrent(ObservationProcessorStep):
    """
    Infer sign of motor current from velocity or load, create signed variants.
    
    Sign inference: load_raw > 0 → +1, load_raw < 0 → -1, else velocity direction, else 0
    
    Output fields added:
    - {motor}.current_raw_signed: Signed raw current
    - {motor}.current_ma_signed: Signed current in mA
    - {motor}.torque_raw_signed: Signed raw torque
    """

    motor_names: list[str]
    current_raw_to_ma: float = 6.5

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Add signed current and torque features for each motor."""
        obs_features = features.get(PipelineFeatureType.OBSERVATION, {})
        for motor in self.motor_names:
            obs_features[f"{motor}.current_raw_signed"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
            obs_features[f"{motor}.current_ma_signed"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
            obs_features[f"{motor}.torque_raw_signed"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        load_raw = np.array([float(obs.get(f"{motor}.load_raw", 0.0)) for motor in self.motor_names])
        vel = np.array([float(obs.get(f"{motor}.vel", 0.0)) for motor in self.motor_names])
        signs = infer_motor_torque_sign(load_raw, vel, len(self.motor_names))

        for i, motor in enumerate(self.motor_names):
            raw_abs = abs(float(obs[f"{motor}.current_raw"]))
            obs[f"{motor}.current_raw_signed"] = raw_abs * signs[i]
            obs[f"{motor}.current_ma_signed"] = raw_abs * self.current_raw_to_ma * signs[i]
            obs[f"{motor}.torque_raw_signed"] = float(obs[f"{motor}.torque_raw"]) * signs[i]

        return obs


# ApplyTorqueCalibration was removed. Use TorqueEstimatorProcessorStep from the
# dynamics sub-package for physics-based torque estimation instead.
# (grep for ApplyTorqueCalibration → this file)
