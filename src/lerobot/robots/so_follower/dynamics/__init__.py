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
SO arm rigid-body dynamics and torque estimation module.

This module provides tools for:
1. Loading SO101/SO100 URDF files and extracting kinematics/dynamics
2. Computing symbolic dynamics equations (M, G, C matrices)
3. Estimating joint torques from motor currents using dynamics models

Main classes:
  - URDFLoader: Load and validate URDF files
  - SymbolicDynamicsCompiler: Compile dynamics to symbolic functions
  - SOArmDynamicsModel: High-level dynamics API
  - TorqueEstimator: Inverse dynamics torque estimation

Per-robot calibration adapters have been removed. Per-motor parameters should be
set directly on the `TorqueEstimator` instance when needed.
"""

import logging
from pathlib import Path
from typing import Optional

from .dynamics_matrices import SOArmDynamicsModel
from .motor_parameters import (
    SO101_FOLLOWER_GEAR_RATIOS,
    SO101_GEAR_RATIOS,
    SO101_LEADER_GEAR_RATIOS,
    STS3215_CURRENT_RAW_TO_mA,
    STS3215_ROTOR_INERTIA_kg_m2,
    STS3215_TORQUE_CONSTANT_mNm_PER_A,
    get_gear_ratio,
)
from .friction_calibration import (
    DEFAULT_FRICTION_MODEL,
    build_dynamics_calibration_path,
    get_friction_coulomb_Fc,
    get_friction_epsilon,
    get_friction_stribeck_Fs,
    get_friction_stribeck_vs,
    get_friction_viscous_B,
    load_dynamics_calibration_payload,
    normalize_friction_model_name,
    resolve_active_friction_model,
    resolve_friction_parameters,
)
from .lpf_state_estimator import LPFEstimator
from .ekf_state_estimator import EKFEstimator, EKFConfig
from .dynamics_types import TorqueEstimate
from .signal_filters import SignalFilter, complementary_filter_update
from .tcp_wrench_processor import TCPWrenchProcessorStep
from .hpi_window_buffer import HpiWindowBuffer
from .static_equilibrium import StaticEquilibriumGate
from .offline_recompute import (
    MOTOR_NAMES,
    PinocchioContext,
    RecomputeContext,
    build_pinocchio_context,
    build_recompute_context,
    build_variant_state,
    iter_episode_frames,
    load_dynamics_model,
    recompute_episode_frames,
    recompute_tau_ext,
    recompute_tcp_wrench,
    recompute_tcp_wrench_local,
    assemble_v4_state,
    variant_tau_ext,
)
# Backward-compat alias so existing code importing TorqueEstimator still works
TorqueEstimator = LPFEstimator
from .symbolic_dynamics import SymbolicDynamicsCompiler
from .symbolic_export import SymbolicDynamicsExporter
from .torque_estimator_processor import TorqueEstimatorProcessorStep
from .variant_obs_processor import VariantObsProcessorStep
from .urdf_loader import URDFLoader

logger = logging.getLogger(__name__)


# Calibration adapters removed: per-motor tuning is handled directly on the `TorqueEstimator` instance.


__all__ = [
    # Motor parameters
    "STS3215_TORQUE_CONSTANT_mNm_PER_A",
    "STS3215_CURRENT_RAW_TO_mA",
    "STS3215_ROTOR_INERTIA_kg_m2",
    "SO101_FOLLOWER_GEAR_RATIOS",
    "SO101_LEADER_GEAR_RATIOS",
    "SO101_GEAR_RATIOS",
    "get_gear_ratio",
    "DEFAULT_FRICTION_MODEL",
    "build_dynamics_calibration_path",
    "get_friction_coulomb_Fc",
    "get_friction_epsilon",
    "get_friction_stribeck_Fs",
    "get_friction_stribeck_vs",
    "get_friction_viscous_B",
    "load_dynamics_calibration_payload",
    "normalize_friction_model_name",
    "resolve_active_friction_model",
    "resolve_friction_parameters",
    # Dynamics
    "URDFLoader",
    "SymbolicDynamicsCompiler",
    "SymbolicDynamicsExporter",
    "SOArmDynamicsModel",
    # Estimator backends
    "LPFEstimator",
    "EKFEstimator",
    "EKFConfig",
    "TorqueEstimate",
    "TorqueEstimator",   # backward-compat alias for LPFEstimator
    # Shared helpers
    "SignalFilter",
    "complementary_filter_update",
    "MOTOR_NAMES",
    "PinocchioContext",
    "RecomputeContext",
    "build_pinocchio_context",
    "build_recompute_context",
    "build_variant_state",
    "iter_episode_frames",
    "load_dynamics_model",
    "recompute_episode_frames",
    "recompute_tau_ext",
    "recompute_tcp_wrench",
    "recompute_tcp_wrench_local",
    "assemble_v4_state",
    "variant_tau_ext",
    # Processor steps
    "TorqueEstimatorProcessorStep",
    "TCPWrenchProcessorStep",
    "VariantObsProcessorStep",
    "HpiWindowBuffer",
    "StaticEquilibriumGate",
]
