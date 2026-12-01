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
STS3215 motor and SO101 arm geometric parameters.

References:
- STS3215 datasheet: Feetech servo motor specifications
- SO101 assembly: so101.md (gear ratios differ between leader/follower)
"""

import numpy as np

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

# ============================================================================
# STS3215 Servo Motor Constants (from Feetech datasheet & observation_processors.py)
# ============================================================================

# Motor electrical characteristics
STS3215_TORQUE_CONSTANT_mNm_PER_A = 31.8  # Motor torque constant (milliNewton-meters per Ampere)
STS3215_CURRENT_RAW_TO_mA = 6.5  # Raw current units → mA (from servo protocol)
STS3215_ROTOR_INERTIA_kg_m2 = 0.00012  # Typical rotor inertia (kg⋅m²)
STS3215_ARMATURE_INERTIA_kg_m2 = STS3215_ROTOR_INERTIA_kg_m2  # alias used as Jm in backlash predictor

# Mechanical / transmission characteristics
# ----------------------------------------------------------------------------
# Gearbox transmission efficiency η: the fraction of the ideal Kt·I·N motor torque
# that actually reaches the joint output. The metal STS3215 gear train dissipates a
# significant fraction to internal friction, so the ideal product overestimates true
# joint torque — this is why uncorrected τ_ext came out "bigger than physically
# possible". This is a *scale* applied in current→torque conversion.
#
# DEFAULT IS 1.0 ON PURPOSE: the existing friction calibrations were fit against the
# un-scaled motor torque, so changing the scale globally would desync them. The proper
# value is fit from known-load ground-truth data (scripts/hpi_ekf_tune.py, E021 replay)
# and applied via the calibration payload / SOArmDynamicsModel.motor_efficiency together
# with a re-fit friction set, keeping the model self-consistent.
STS3215_DEFAULT_GEARBOX_EFFICIENCY = 1.0

# Datasheet stall (peak) torque at the SERVO OUTPUT for the standard 1/345 gearbox at
# ~12 V (≈30 kgf·cm). Used as a *conservative* absolute ceiling for the rendered
# force-feedback torque on the leader (human safety). For joints with a different reduction
# R (e.g. the SO-101 leader's 1/191 and 1/147 joints) the output stall scales linearly
# with R relative to the reference 1/345 servo — see physical_joint_torque_limit().
STS3215_STALL_TORQUE_Nm = 2.94
STS3215_REFERENCE_GEAR_REDUCTION = 345.0

# Datasheet stall current (A) at ~12 V. A measured current above this is non-physical
# (sensor glitch), so current→torque conversion clips to ±this value. This bounds the
# torque estimate to what the motor can physically draw *independently of η* (preserving
# signal shape), unlike a fixed torque clamp which would flatten the signal when η=1.0.
STS3215_STALL_CURRENT_A = 3.0

# ============================================================================
# SO101 Arm Geometry
# ============================================================================
#
# Hardware frame and URDF frame (so101_new_calib.urdf) are identical.
# No sign conversion is needed between hardware observations and Pinocchio dynamics.

# FOLLOWER ARM (LeRobot uses follower for imitation learning)
# All joints use 1/345 gear ratio for uniform torque handling
SO101_FOLLOWER_GEAR_RATIOS = {
    "shoulder_pan": 1 / 345,
    "shoulder_lift": 1 / 345,
    "elbow_flex": 1 / 345,
    "wrist_flex": 1 / 345,
    "wrist_roll": 1 / 345,
    "gripper": 1 / 345,
}

# LEADER ARM (for reference; used in teleoperator)
# Variable gear ratios: higher for weight-bearing joints, lower for dexterity
SO101_LEADER_GEAR_RATIOS = {
    "shoulder_pan": 1 / 191,
    "shoulder_lift": 1 / 345,
    "elbow_flex": 1 / 191,
    "wrist_flex": 1 / 147,
    "wrist_roll": 1 / 147,
    "gripper": 1 / 147,
}

# Default: Use follower ratios for SO101Follower robot
SO101_GEAR_RATIOS = SO101_FOLLOWER_GEAR_RATIOS

# ============================================================================
# SO100 Arm Gear Ratios
# ============================================================================
# SO-ARM100 follower uses the same STS3215 servos and 1/345 output ratio.
SO100_FOLLOWER_GEAR_RATIOS = {
    "shoulder_pan": 1 / 345,
    "shoulder_lift": 1 / 345,
    "elbow_flex": 1 / 345,
    "wrist_flex": 1 / 345,
    "wrist_roll": 1 / 345,
    "gripper": 1 / 345,
}

SO100_FOLLOWER_FRICTION_DEFAULTS = {
    "viscous_B":  0.60,
    "coulomb_Fc": 0.052,
    "epsilon":    0.05,
    "kappa":      0.0,   # load-coupling coefficient (neutral until calibrated)
    "delta":      2.0,   # Stribeck shape exponent
    "overrides":  {},
}

# ============================================================================
# Friction Parameters
# ============================================================================
# Friction model: τ_fric = -(B·dq + F_c·tanh(dq/ε))
#   B:  viscous damping  (N·m·s/rad) — from so101_new_calib.xml <joint damping="..."/>
#   Fc: Coulomb friction (N·m)       — from so101_new_calib.xml <joint frictionloss="..."/>
#   ε:  velocity threshold (rad/s)   — tanh smoothing sharpness, typical range 0.01–0.1
#
# Extended Model C adds:
#   kappa: load-coupling coefficient (neutral=0 → identical to Model B)
#   delta: Stribeck shape exponent (2.0 → identical to previous hardcoded value)
#
# Uniform defaults for all joints. Per-joint overrides will be populated by calibration.

SO101_FOLLOWER_FRICTION_DEFAULTS = {
    "viscous_B":  0.60,   # N·m·s/rad
    "coulomb_Fc": 0.052,  # N·m
    "epsilon":    0.05,   # rad/s
    "kappa":      0.0,    # load-coupling coefficient (neutral until calibrated)
    "delta":      2.0,    # Stribeck shape exponent
    "overrides":  {},     # {motor_name: {"viscous_B": ..., "coulomb_Fc": ..., "epsilon": ...}}
}

SO101_LEADER_FRICTION_DEFAULTS = {
    "viscous_B":  0.60,   # N·m·s/rad
    "coulomb_Fc": 0.052,  # N·m
    "epsilon":    0.05,   # rad/s
    "kappa":      0.0,
    "delta":      2.0,
    "overrides":  {},
}


# ============================================================================
# Helper Functions
# ============================================================================


def get_gear_ratio(motor_name: str, robot_type: str = "so101_follower") -> float:
    """
    Get gear ratio for a specific motor on a specific robot type.

    Args:
        motor_name: One of {shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper}
        robot_type: One of {so101_follower, so101_leader}

    Returns:
        Gear ratio (as fraction, e.g., 1/345)

    Raises:
        ValueError: If motor_name or robot_type not recognized
    """
    if robot_type in ("so101_follower", "so_follower"):
        ratios = SO101_FOLLOWER_GEAR_RATIOS
    elif robot_type == "so100_follower":
        ratios = SO100_FOLLOWER_GEAR_RATIOS
    elif robot_type == "so101_leader":
        ratios = SO101_LEADER_GEAR_RATIOS
    else:
        raise ValueError(f"Unknown robot_type: {robot_type}")

    if motor_name not in ratios:
        raise ValueError(f"Unknown motor_name: {motor_name}. Valid: {list(ratios.keys())}")

    return ratios[motor_name]


def physical_joint_torque_limit(motor_name: str, robot_type: str = "so101_follower") -> float:
    """Absolute achievable joint-torque ceiling (N·m, magnitude) for one motor.

    Derived from the STS3215 datasheet output stall torque, scaled by this joint's gear
    reduction relative to the reference 1/345 servo. Used to clamp both the estimated motor
    torque (so τ_ext can never exceed what the hardware can produce) and the rendered
    force-feedback command on the leader.
    """
    reduction = 1.0 / get_gear_ratio(motor_name, robot_type)
    return STS3215_STALL_TORQUE_Nm * (reduction / STS3215_REFERENCE_GEAR_REDUCTION)


def clamp_joint_torque(
    tau: np.ndarray,
    motor_names: list[str],
    robot_type: str = "so101_follower",
) -> np.ndarray:
    """Saturate each joint torque to ±physical_joint_torque_limit (symmetric magnitude clamp).

    Used by the force-feedback path as a conservative absolute ceiling on the rendered
    leader torque. Not used to clamp the torque *estimate* — see clamp_motor_current_A.
    """
    tau = np.asarray(tau, dtype=float).reshape(-1)
    limits = np.array(
        [physical_joint_torque_limit(m, robot_type) for m in motor_names], dtype=float
    )
    return np.clip(tau, -limits, limits)


def clamp_motor_current_A(i_A: np.ndarray) -> np.ndarray:
    """Clip motor current (A) to ±STS3215_STALL_CURRENT_A.

    Bounds the current→torque estimate to a physically drawable value while preserving
    signal shape, independent of the efficiency factor η. A reading above stall current is
    treated as a sensor glitch.
    """
    return np.clip(np.asarray(i_A, dtype=float), -STS3215_STALL_CURRENT_A, STS3215_STALL_CURRENT_A)


def _get_friction_defaults(robot_type: str) -> dict:
    if robot_type in ("so101_follower", "so_follower"):
        return SO101_FOLLOWER_FRICTION_DEFAULTS
    elif robot_type == "so100_follower":
        return SO100_FOLLOWER_FRICTION_DEFAULTS
    elif robot_type == "so101_leader":
        return SO101_LEADER_FRICTION_DEFAULTS
    else:
        raise ValueError(f"Unknown robot_type: {robot_type}")


def infer_motor_torque_sign(
    load_raw: np.ndarray | None,
    dq: np.ndarray | None,
    n_motors: int,
) -> np.ndarray:
    """Infer per-motor torque direction sign from load_raw (primary) or dq (fallback).

    load_raw from Feetech servos represents the external load on the output shaft,
    which opposes motor torque — so its sign is negated to get the motor drive direction.
    Falls back to velocity direction when load_raw is zero or unavailable.
    """
    if load_raw is not None:
        sign = -np.sign(np.asarray(load_raw, dtype=float).reshape(-1))
        if dq is not None:
            dq_arr = np.asarray(dq, dtype=float).reshape(-1)
            zero_mask = sign == 0
            sign[zero_mask] = np.sign(dq_arr[zero_mask])
    elif dq is not None:
        sign = np.sign(np.asarray(dq, dtype=float).reshape(-1))
    else:
        sign = np.ones(n_motors, dtype=float)
    sign[sign == 0] = 0.0
    return sign


def get_torque_direction(motor_name: str, robot_type: str = "so101_follower") -> float:
    """Return the dataset sign convention for raw motor torque for a given motor.

    Historically the SO101 follower datasets use a +1 multiplier for the
    motor torque direction when converting current→torque. If a robot type
    requires an inverted sign, update this function accordingly.
    """
    # For now all supported motors use the same positive convention.
    return 1.0


def compute_motor_torque_signed(
    i_motor_raw: np.ndarray,
    load_raw: np.ndarray | None,
    dq: np.ndarray | None,
    gear_ratios: dict[str, float],
    motor_names: list[str],
) -> np.ndarray:
    """Convert raw motor currents to signed joint torques (N·m).

    Positive when the motor drives in the positive hardware direction.
    Sign is inferred from load_raw (primary) or dq (fallback).

    Args:
        i_motor_raw: Unsigned raw current values (ADC units). Shape (n,).
        load_raw: Raw load register values from servo (sign proxy). Shape (n,) or None.
        dq: Joint velocities (rad/s), used as sign fallback when load_raw is absent. Shape (n,).
        gear_ratios: Per-motor gear ratio dict (e.g. SO101_FOLLOWER_GEAR_RATIOS).
        motor_names: Ordered list of motor names matching i_motor_raw.

    Returns:
        Signed joint torques (N·m). Shape (n,).
    """
    i_A = np.asarray(i_motor_raw, dtype=float) * STS3215_CURRENT_RAW_TO_mA / 1000.0
    n = len(motor_names)
    tau_mag = np.zeros(n)
    for idx, name in enumerate(motor_names):
        if name not in gear_ratios:
            continue
        tau_mag[idx] = (
            i_A[idx]
            * STS3215_TORQUE_CONSTANT_mNm_PER_A
            * (1.0 / gear_ratios[name])
            / 1000.0  # mNm → N·m
        )
    sign = infer_motor_torque_sign(load_raw, dq, n)
    return tau_mag * sign


