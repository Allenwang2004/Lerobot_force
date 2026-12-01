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

"""Dynamic friction calibration workflow for SO follower robots."""

from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from lerobot.motors.feetech.feetech import OperatingMode
from lerobot.robots import Robot, RobotConfig, make_robot_from_config
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.utils.robot_utils import precise_sleep

from .dynamics_matrices import SOArmDynamicsModel, get_default_urdf_path
from .friction_calibration import (
    DEFAULT_FRICTION_MODEL,
    MODEL_A_NAME,
    MODEL_B_NAME,
    build_dynamics_calibration_path,
    normalize_friction_model_name,
    save_dynamics_calibration_payload,
)
from .motor_parameters import (
    SO101_FOLLOWER_FRICTION_DEFAULTS,
    infer_motor_torque_sign,
)
from .signal_filters import SignalFilter
from .lpf_state_estimator import LPFEstimator as TorqueEstimator, LPF_CUTOFF_HZ  # backward-compat alias + LPF default

logger = logging.getLogger(__name__)

# URDF path is resolved per robot_type at runtime via get_default_urdf_path().

# Default friction prior from the URDF (damping / frictionloss / Stribeck defaults).
# Used as Tikhonov regularization anchor so fitted parameters stay physically plausible.
_FRICTION_PRIOR: dict[str, float] = {
    "viscous_B":   SO101_FOLLOWER_FRICTION_DEFAULTS["viscous_B"],    # 0.60 N·m·s/rad
    "coulomb_Fc":  SO101_FOLLOWER_FRICTION_DEFAULTS["coulomb_Fc"],   # 0.052 N·m
    "epsilon":     SO101_FOLLOWER_FRICTION_DEFAULTS["epsilon"],       # 0.05 rad/s
    "stribeck_Fs": SO101_FOLLOWER_FRICTION_DEFAULTS["coulomb_Fc"],   # same as Fc
    "stribeck_vs": 0.1,                                               # rad/s
}


@dataclass
class SOFrictionCalibrationConfig:
    robot: RobotConfig
    sweep_speeds_deg_s: list[float] = field(default_factory=lambda: [5.0, 10.0, 20.0])
    control_hz: int = 25
    sample_hz: int = 25
    midpoint_move_s: float = 2.5
    settle_s: float = 0.75
    max_sweep_span_deg: float = 15.0
    min_sweep_span_deg: float = 8.0
    max_segment_s: float = 12.0
    model_selection: str = DEFAULT_FRICTION_MODEL
    auto_select_r2_margin: float = 0.02
    wrist_roll_and_gripper_weight: float = 2.0
    output_dir: str | Path | None = None
    save_raw_csv: bool = True
    # Signal processing: EMA low-pass filter applied per segment before fitting.
    lpf_cutoff_hz: float | None = None
    # Discard samples where |dq_motor| < this threshold (rad/s) to exclude
    # reversal transients and zero-crossing noise from the friction fit.
    min_vel_rad_s: float = 0.05
    # Tikhonov regularization weight toward URDF default friction parameters.
    regularization_weight: float = 0.5
    # Upper bound for the Stribeck shape exponent δ during fitting.
    # δ controls how sharply friction transitions from static (Fs) to kinetic (Fc).
    # The default (5.0) is too tight — most joints saturate at it.  20.0 gives the
    # optimiser room for the sharp metal-on-metal transitions seen in these joints.
    stribeck_delta_max: float = 20.0
    # Stream torque breakdown to a Rerun viewer during sweeps.
    visualize: bool = False

@dataclass
class FitResult:
    model_name: str
    parameters: dict[str, float]
    rmse: float
    mae: float
    r2: float


def _deg_to_rad(value: np.ndarray | float) -> np.ndarray | float:
    return np.deg2rad(value)


def _rad_to_deg(value: np.ndarray | float) -> np.ndarray | float:
    return np.rad2deg(value)


def _motor_weight(config: SOFrictionCalibrationConfig, motor_name: str) -> float:
    if motor_name in {"wrist_roll", "gripper"}:
        return float(config.wrist_roll_and_gripper_weight)
    return 1.0


def _get_motor_calibration(robot: Robot, motor_name: str) -> Any:
    if robot.calibration is None or motor_name not in robot.calibration:
        raise RuntimeError(f"Missing standard calibration for motor '{motor_name}'")
    return robot.calibration[motor_name]


_GRIPPER_MOTOR_NAME = "gripper"


def _midpoint_target_deg(robot: Robot) -> dict[str, float]:
    """Return the sweep midpoint for each motor in its normalised units.

    Arm joints (DEGREES mode): 0° is the physical centre of range_min/range_max,
    so 0.0 is always valid and gives equal room in both directions.

    Gripper (RANGE_0_100 mode): the range is 0–100 (closed to open), so 50.0
    is the centre and gives equal room for positive and negative sweeps.
    """
    midpoints: dict[str, float] = {}
    for motor in robot.bus.motors:
        midpoints[motor] = 50.0 if motor == _GRIPPER_MOTOR_NAME else 0.0
    return midpoints


def _safe_span_deg(
    robot: Robot,
    motor_name: str,
    config: SOFrictionCalibrationConfig,
    midpoint_deg: float = 0.0,
) -> float:
    """Compute the symmetric sweep span available from midpoint_deg.

    Arm joints (DEGREES mode): zero is at the raw midpoint (range_min+range_max)/2,
    so each side has (range_max - range_min)/2 * 360/4095 degrees of room.

    Gripper (RANGE_0_100 mode): the usable range is [0, 100] percent, so from
    midpoint 50 each side has 50 units of room.
    """
    cal = _get_motor_calibration(robot, motor_name)
    if motor_name == _GRIPPER_MOTOR_NAME:
        left_margin = max(midpoint_deg, 0.0)
        right_margin = max(100.0 - midpoint_deg, 0.0)
    else:
        raw_to_deg = 360.0 / 4095.0
        half_range = max(cal.range_max - cal.range_min, 0) * raw_to_deg / 2.0
        left_margin = half_range
        right_margin = half_range
    span = min(config.max_sweep_span_deg, max(config.min_sweep_span_deg, 0.40 * min(left_margin, right_margin)))
    return max(span, config.min_sweep_span_deg)


def _ensure_position_mode(robot: Robot) -> None:
    """Set all motors to position control mode."""
    for motor in robot.bus.motors:
        robot.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)


def _smooth_move_to(robot: Robot, target_pos_deg: dict[str, float], duration_s: float, fps: int) -> None:
    start_pos = robot.bus.sync_read("Present_Position")
    steps = max(int(duration_s * fps), 1)
    command_period = 1.0 / max(fps, 1)

    _ensure_position_mode(robot)
    robot.bus.enable_torque()

    next_cmd_t = time.perf_counter()
    for step in range(steps + 1):
        alpha = step / steps
        goal = {
            motor: float(start_pos[motor] * (1.0 - alpha) + target_pos_deg[motor] * alpha)
            for motor in robot.bus.motors
        }
        robot.bus.sync_write("Goal_Position", goal)
        precise_sleep(max(next_cmd_t - time.perf_counter(), 0.0))
        next_cmd_t += command_period

    robot.bus.sync_write("Goal_Position", target_pos_deg)


def _read_telemetry(robot: Robot) -> dict[str, dict[str, float]]:
    return {
        "position": robot.bus.sync_read("Present_Position"),
        "velocity": robot.bus.sync_read("Present_Velocity"),
        "current_raw": robot.bus.sync_read("Present_Current", normalize=False),
        "load_raw": robot.bus.sync_read("Present_Load", normalize=False),
    }


def _fit_model_a(
    dq: np.ndarray,
    N: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    prior: dict[str, float] | None = None,
    regularization_weight: float = 0.0,
) -> FitResult:
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError("scipy is required for dynamic friction calibration fitting") from exc

    def residual(params: np.ndarray) -> np.ndarray:
        viscous_B, coulomb_Fc, epsilon, kappa = params
        eps = max(float(epsilon), 1e-6)
        tanh_term = np.tanh(dq / eps)
        prediction = viscous_B * dq + coulomb_Fc * tanh_term + kappa * np.abs(N) * tanh_term
        data_res = (prediction - target) * np.sqrt(weights)
        if prior is not None and regularization_weight > 0.0:
            w = np.sqrt(regularization_weight)
            reg_res = np.array([
                w * (viscous_B - prior["viscous_B"]) / max(abs(prior["viscous_B"]), 1e-6),
                w * (coulomb_Fc - prior["coulomb_Fc"]) / max(abs(prior["coulomb_Fc"]), 1e-6),
                w * (kappa - prior.get("kappa", 0.0)) / max(abs(prior.get("kappa", 0.0)), 1e-6),
            ])
            return np.concatenate([data_res, reg_res])
        return data_res

    result = least_squares(
        residual,
        x0=np.array([0.05, 0.05, 0.05, 0.0], dtype=float),
        bounds=(np.array([0.0, 0.0, 1e-4, 0.0], dtype=float), np.array([10.0, 10.0, 1.0, 10.0], dtype=float)),
        loss="soft_l1",
    )
    viscous_B, coulomb_Fc, epsilon, kappa = result.x
    eps = max(float(epsilon), 1e-6)
    prediction = viscous_B * dq + coulomb_Fc * np.tanh(dq / eps) + kappa * np.abs(N) * np.tanh(dq / eps)
    rmse = float(np.sqrt(np.average((prediction - target) ** 2, weights=weights)))
    mae = float(np.average(np.abs(prediction - target), weights=weights))
    denom = float(np.sum(weights * (target - np.average(target, weights=weights)) ** 2))
    r2 = 1.0 - float(np.sum(weights * (prediction - target) ** 2)) / denom if denom > 1e-12 else 0.0
    return FitResult(
        model_name=MODEL_A_NAME,
        parameters={
            "viscous_B": float(viscous_B),
            "coulomb_Fc": float(coulomb_Fc),
            "epsilon": float(epsilon),
            "kappa": float(kappa),
        },
        rmse=rmse,
        mae=mae,
        r2=r2,
    )


def _fit_model_b(
    dq: np.ndarray,
    N: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    prior: dict[str, float] | None = None,
    regularization_weight: float = 0.0,
    delta_max: float = 20.0,
) -> FitResult:
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError("scipy is required for dynamic friction calibration fitting") from exc

    def residual(params: np.ndarray) -> np.ndarray:
        viscous_B, coulomb_Fc, stribeck_Fs, stribeck_vs, epsilon, delta, kappa = params
        eps = max(float(epsilon), 1e-6)
        vs = max(float(stribeck_vs), 1e-6)
        d = max(float(delta), 0.5)
        stribeck_scale = coulomb_Fc + (stribeck_Fs - coulomb_Fc) * np.exp(-((np.abs(dq) / vs) ** d))
        tanh_term = np.tanh(dq / eps)
        prediction = viscous_B * dq + stribeck_scale * tanh_term + kappa * np.abs(N) * tanh_term
        data_res = (prediction - target) * np.sqrt(weights)
        if prior is not None and regularization_weight > 0.0:
            w = np.sqrt(regularization_weight)
            reg_res = np.array([
                w * (viscous_B - prior["viscous_B"]) / max(abs(prior["viscous_B"]), 1e-6),
                w * (coulomb_Fc - prior["coulomb_Fc"]) / max(abs(prior["coulomb_Fc"]), 1e-6),
                w * (stribeck_Fs - prior["stribeck_Fs"]) / max(abs(prior["stribeck_Fs"]), 1e-6),
                w * (kappa - prior.get("kappa", 0.0)) / max(abs(prior.get("kappa", 0.0)), 1e-6),
            ])
            return np.concatenate([data_res, reg_res])
        return data_res

    result = least_squares(
        residual,
        x0=np.array([0.05, 0.05, 0.08, 0.10, 0.05, 2.0, 0.0], dtype=float),
        bounds=(
            np.array([0.0, 0.0, 0.0, 1e-4, 1e-4, 0.5, 0.0], dtype=float),
            np.array([10.0, 10.0, 10.0, 10.0, 1.0, float(delta_max), 10.0], dtype=float),
        ),
        loss="soft_l1",
    )
    viscous_B, coulomb_Fc, stribeck_Fs, stribeck_vs, epsilon, delta, kappa = result.x
    eps = max(float(epsilon), 1e-6)
    vs = max(float(stribeck_vs), 1e-6)
    d = max(float(delta), 0.5)
    stribeck_scale = coulomb_Fc + (stribeck_Fs - coulomb_Fc) * np.exp(-((np.abs(dq) / vs) ** d))
    tanh_term = np.tanh(dq / eps)
    prediction = viscous_B * dq + stribeck_scale * tanh_term + kappa * np.abs(N) * tanh_term
    rmse = float(np.sqrt(np.average((prediction - target) ** 2, weights=weights)))
    mae = float(np.average(np.abs(prediction - target), weights=weights))
    denom = float(np.sum(weights * (target - np.average(target, weights=weights)) ** 2))
    r2 = 1.0 - float(np.sum(weights * (prediction - target) ** 2)) / denom if denom > 1e-12 else 0.0
    return FitResult(
        model_name=MODEL_B_NAME,
        parameters={
            "viscous_B": float(viscous_B),
            "coulomb_Fc": float(coulomb_Fc),
            "stribeck_Fs": float(stribeck_Fs),
            "stribeck_vs": float(stribeck_vs),
            "epsilon": float(epsilon),
            "delta": float(delta),
            "kappa": float(kappa),
        },
        rmse=rmse,
        mae=mae,
        r2=r2,
    )


def _fit_model_c(
    dq: np.ndarray,
    target: np.ndarray,
    N: np.ndarray,
    weights: np.ndarray,
    prior: dict[str, float] | None = None,
    regularization_weight: float = 0.0,
    delta_max: float = 20.0,
) -> FitResult:
    """Backward-compatible wrapper for legacy callers.

    The calibration pipeline now uses only two load-dependent model families.
    This wrapper preserves the old import path while forwarding to the new
    load-dependent Stribeck fit.
    """
    return _fit_model_b(
        dq,
        N,
        target,
        weights,
        prior=prior,
        regularization_weight=regularization_weight,
        delta_max=delta_max,
    )


def _choose_model(model_a: FitResult, model_b: FitResult, selection: str, margin: float) -> str:
    selection = normalize_friction_model_name(selection)
    if selection in {MODEL_A_NAME, MODEL_B_NAME}:
        return selection
    # Auto-select the best load-dependent model.
    if model_b.r2 >= model_a.r2 - margin:
        return MODEL_B_NAME
    return MODEL_A_NAME


def _make_sweep_rerun_logger(
    dynamics_model: SOArmDynamicsModel,
    motor_order: list[str],
    robot_type: str,
    lpf_cutoff_hz: float | None,
) -> Callable[[dict, str, str, float], None]:
    """Return a per-sample callback that logs the torque breakdown to Rerun.

    Returns a no-op lambda when rerun is not installed.  Rerun must already be
    initialised by the caller (via init_rerun) before the callback is invoked;
    any logging errors are caught silently so they never interrupt a sweep.

    Uses TorqueEstimator for signal filtering so the calibration visualisation
    matches the live pipeline exactly.

    Path hierarchy mirrors log_motor_signals_to_rerun in rerun_visualization.py:
        joint/{motor}/raw/          — unprocessed register values
        joint/{motor}/filtered/     — complementary-filtered and EMA-smoothed signals
        joint/{motor}/model/        — individual dynamics terms (motor, gravity, coriolis)
        joint/{motor}/estimated/    — friction residual (motor − gravity − coriolis)
    """
    try:
        import rerun as rr
    except ImportError:
        logger.warning("rerun not installed; calibration visualisation disabled")
        return lambda *_: None

    cutoff = lpf_cutoff_hz if lpf_cutoff_hz is not None else LPF_CUTOFF_HZ
    estimator = TorqueEstimator(
        dynamics_model=dynamics_model,
        motor_names=motor_order,
        robot_type=robot_type,
        velocity_filter_cutoff_hz=cutoff,
    )
    # EMA filter for signed current (not inside TorqueEstimator — current signing
    # happens outside and only the magnitude is passed to the estimator).
    cur_filters: dict[str, SignalFilter] = {}
    prev_phase: list[str] = [""]

    def log_sample(telemetry: dict, motor_name: str, phase_name: str, elapsed_s: float) -> None:
        try:
            if phase_name != prev_phase[0]:
                estimator.reset()
                cur_filters.clear()
                prev_phase[0] = phase_name

            motor_index = motor_order.index(motor_name)
            q = np.deg2rad(np.array([float(telemetry["position"][m]) for m in motor_order]))
            # Present_Velocity is raw steps/s; 1 step = 360/4095 deg → rad/s.
            dq_hw = np.deg2rad(
                np.array([float(telemetry["velocity"][m]) for m in motor_order]) * (360.0 / 4095.0)
            )
            current_raw = np.array([float(telemetry["current_raw"][m]) for m in motor_order])
            load_raw = np.array([float(telemetry["load_raw"][m]) for m in motor_order])

            # Sign current for the active motor using load_raw (primary) and hw velocity.
            signs = infer_motor_torque_sign(
                load_raw[motor_index : motor_index + 1],
                dq_hw[motor_index : motor_index + 1],
                1,
            )
            current_signed = current_raw[motor_index] * float(signs[0])

            # EMA LPF on signed current (matches LowPassObservation in live pipeline).
            sig_key_c = f"c_{motor_name}"
            if sig_key_c not in cur_filters:
                cur_filters[sig_key_c] = SignalFilter(n_signals=1, cutoff_hz=cutoff)
            current_signed_lp = float(
                cur_filters[sig_key_c].step(np.array([current_signed]), elapsed_s)[0]
            )
            # Build per-motor raw unsigned current vector for estimate_torque.
            i_motor_raw = np.array([abs(current_raw[m_i]) for m_i in range(len(motor_order))])
            i_motor_raw[motor_index] = abs(current_signed_lp)

            # Run estimator — velocity filtering is internal (comp + EMA).
            result = estimator.estimate_torque(
                q, np.zeros(len(motor_order)), i_motor_raw,
                load_raw=load_raw,
                dq_hw=dq_hw,
                t=elapsed_s,
            )

            dq_est = result.vel_rad
            motor_tau = float(result.tau_motor[motor_index])
            friction_residual = motor_tau - float(result.tau_gravity[motor_index]) - float(result.tau_coriolis[motor_index])

            b = f"joint/{motor_name}"
            rr.log(f"{b}/raw/pos",             rr.Scalars(float(np.rad2deg(q[motor_index]))))
            rr.log(f"{b}/raw/vel",             rr.Scalars(float(np.rad2deg(dq_hw[motor_index]))))
            rr.log(f"{b}/raw/current",         rr.Scalars(float(current_raw[motor_index])))
            rr.log(f"{b}/raw/current_signed",  rr.Scalars(float(current_signed)))
            if lpf_cutoff_hz is not None:
                rr.log(f"{b}/filtered/vel_rad",    rr.Scalars(float(dq_est[motor_index])))
                rr.log(f"{b}/filtered/current",    rr.Scalars(float(current_signed_lp)))
            rr.log(f"{b}/model/tau_motor",     rr.Scalars(float(motor_tau)))
            rr.log(f"{b}/model/tau_gravity",   rr.Scalars(float(result.tau_gravity[motor_index])))
            rr.log(f"{b}/model/tau_coriolis",  rr.Scalars(float(result.tau_coriolis[motor_index])))
            rr.log(f"{b}/estimated/tau_ext",   rr.Scalars(float(friction_residual)))
        except Exception as exc:
            logger.warning("Rerun logging error: %s", exc, exc_info=True)

    return log_sample


def _collect_segment(
    robot: Robot,
    motor_name: str,
    target_velocity_deg_s: float,
    target_span_deg: float,
    config: SOFrictionCalibrationConfig,
    phase_name: str,
    rows: list[dict[str, Any]],
    direction_label: str,
    on_sample: Callable[[dict, str, str, float], None] | None = None,
) -> None:
    """Drive the active motor along a linear position ramp and collect telemetry.

    All motors remain in position mode throughout. The ramp duration is determined
    by target_span_deg / |target_velocity_deg_s|, which guarantees the displacement
    bound is respected regardless of motor tracking lag.
    """
    sample_period = 1.0 / max(config.sample_hz, 1)
    command_period = 1.0 / max(config.control_hz, 1)
    direction = 1.0 if target_velocity_deg_s >= 0 else -1.0
    speed_deg_s = abs(target_velocity_deg_s)
    ramp_duration_s = min(target_span_deg / max(speed_deg_s, 1e-3), config.max_segment_s)

    # Snapshot all motor positions before the ramp so idle motors hold in place.
    start_positions = robot.bus.sync_read("Present_Position")
    start_pos = float(start_positions[motor_name])
    target_pos = start_pos + direction * target_span_deg

    logger.info(
        "Starting position ramp for %s: speed=%.2f deg/s, direction=%s, span=%.2f deg, duration=%.2fs",
        motor_name,
        speed_deg_s,
        direction_label,
        target_span_deg,
        ramp_duration_s,
    )

    start_time = time.perf_counter()
    next_cmd_t = start_time
    next_sample_t = start_time
    samples_collected = 0

    while True:
        now = time.perf_counter()
        elapsed = now - start_time
        telemetry = _read_telemetry(robot)

        if now >= next_sample_t:
            row: dict[str, Any] = {
                "phase": phase_name,
                "motor": motor_name,
                "direction": direction_label,
                "target_velocity_deg_s": float(target_velocity_deg_s),
                "target_span_deg": float(target_span_deg),
                "elapsed_s": float(elapsed),
            }
            for motor in robot.bus.motors:
                row[f"pos_{motor}"] = float(telemetry["position"][motor])
                row[f"vel_{motor}"] = float(telemetry["velocity"][motor])
                row[f"current_raw_{motor}"] = float(telemetry["current_raw"][motor])
                row[f"load_raw_{motor}"] = float(telemetry["load_raw"][motor])
            rows.append(row)
            samples_collected += 1
            next_sample_t += sample_period
            if on_sample is not None:
                on_sample(telemetry, motor_name, phase_name, elapsed)

        if elapsed >= ramp_duration_s:
            logger.info(
                "Completed position ramp for %s (%s): %.2fs, %d samples",
                motor_name,
                direction_label,
                elapsed,
                samples_collected,
            )
            break

        if now >= next_cmd_t:
            alpha = min(elapsed / ramp_duration_s, 1.0)
            ramp_pos = start_pos + direction * alpha * target_span_deg
            goals = {motor: float(start_positions[motor]) for motor in robot.bus.motors}
            goals[motor_name] = ramp_pos
            robot.bus.sync_write("Goal_Position", goals)
            next_cmd_t += command_period

        precise_sleep(max(min(next_cmd_t, next_sample_t) - time.perf_counter(), 0.0))

    # Hold at the final ramp position so the return move starts cleanly.
    final_goals = {motor: float(start_positions[motor]) for motor in robot.bus.motors}
    final_goals[motor_name] = target_pos
    robot.bus.sync_write("Goal_Position", final_goals)


def _build_payload(
    robot: Robot,
    config: SOFrictionCalibrationConfig,
    rows: list[dict[str, Any]],
    model_selection: str,
    raw_csv_path: Path | None,
    robot_type: str,
    dynamics_model: SOArmDynamicsModel | None = None,
) -> dict[str, Any]:
    if dynamics_model is None:
        dynamics_model = SOArmDynamicsModel(
            urdf_path=get_default_urdf_path(robot_type),
            robot_type=robot_type,
            use_symbolic=False,
        )
    model_id = normalize_friction_model_name(model_selection)
    per_motor: dict[str, Any] = {}
    motor_order = list(robot.bus.motors)
    cutoff = config.lpf_cutoff_hz if config.lpf_cutoff_hz is not None else LPF_CUTOFF_HZ

    # Create one TorqueEstimator reused across all motors.
    # estimator.reset() is called before each motor's sample loop so filter state
    # does not bleed between motors or sweep phases.
    estimator = TorqueEstimator(
        dynamics_model=dynamics_model,
        motor_names=motor_order,
        robot_type=robot_type,
        velocity_filter_cutoff_hz=cutoff,
    )
    # Per-motor EMA for signed current (signed before filtering, matches live pipeline).
    cur_lp_filt = SignalFilter(n_signals=1, cutoff_hz=cutoff)

    for motor_name in motor_order:
        motor_rows = [row for row in rows if row["motor"] == motor_name]
        if not motor_rows:
            continue

        n_rows = len(motor_rows)
        motor_index = motor_order.index(motor_name)
        elapsed = np.array([row["elapsed_s"] for row in motor_rows], dtype=float)
        phases = [row["phase"] for row in motor_rows]

        # All-motor position and hardware velocity arrays (N × n_motors).
        q_all = np.deg2rad(
            np.array([[row[f"pos_{m}"] for m in motor_order] for row in motor_rows], dtype=float)
        )
        # Present_Velocity is sign-magnitude decoded raw steps/s (1 step = 360/4095 deg).
        dq_hw_all = np.deg2rad(
            np.array([[row[f"vel_{m}"] for m in motor_order] for row in motor_rows], dtype=float)
            * (360.0 / 4095.0)
        )
        current_raw = np.array([row[f"current_raw_{motor_name}"] for row in motor_rows], dtype=float)
        load_raw_all = np.array(
            [[row[f"load_raw_{m}"] for m in motor_order] for row in motor_rows], dtype=float
        )

        # ── Velocity filter (comp + EMA) via TorqueEstimator internal filter ──────────────
        # Reset before each motor so segments from different motors don't interfere.
        estimator.reset()
        cur_lp_filt.reset()

        dq_filtered_motor = np.empty(n_rows)
        motor_tau_arr = np.empty(n_rows)
        target_friction_raw = np.empty(n_rows)
        gravity_arr = np.empty(n_rows)

        prev_phase_str: str | None = None
        for i in range(n_rows):
            if phases[i] != prev_phase_str:
                # Phase boundary: reset all filter state.
                estimator.reset()
                cur_lp_filt.reset()
                prev_phase_str = phases[i]

            q_i = q_all[i]
            dq_hw_i = dq_hw_all[i]
            t_i = float(elapsed[i])

            # Sign current for this motor BEFORE EMA filtering (matches live pipeline).
            sign_i = float(infer_motor_torque_sign(
                load_raw_all[i, motor_index:motor_index+1],
                dq_hw_i[motor_index:motor_index+1],
                1,
            )[0])
            current_signed_i = current_raw[i] * sign_i
            current_signed_lp_i = float(
                cur_lp_filt.step(np.array([current_signed_i]), t=t_i)[0]
            )

            # Build per-motor unsigned current vector — only active motor is filtered.
            i_motor_raw = np.zeros(len(motor_order))
            i_motor_raw[motor_index] = abs(current_signed_lp_i)

            result = estimator.estimate_torque(
                q_i, np.zeros(len(motor_order)), i_motor_raw,
                load_raw=load_raw_all[i],
                dq_hw=dq_hw_i,
                t=t_i,
            )

            dq_filtered_motor[i] = float(result.vel_rad[motor_index])
            motor_tau_arr[i] = float(result.tau_motor[motor_index])
            gravity_arr[i] = float(result.tau_gravity[motor_index])
            # Coriolis from the estimator uses filtered velocity for all motors.
            target_friction_raw[i] = (
                float(result.tau_motor[motor_index])
                - float(result.tau_gravity[motor_index])
                - float(result.tau_coriolis[motor_index])
            )

        # Load proxy N_i ≈ g(q)_i during slow single-joint sweeps (M·ddq ≈ 0, C·dq ≈ 0).
        gravity_proxy = gravity_arr.copy()

        # Residual LPF smoother on target_friction (post-processing, not an input filter).
        if config.lpf_cutoff_hz is not None:
            target_filtered = np.empty_like(target_friction_raw)
            filt_tf = SignalFilter(n_signals=1, cutoff_hz=config.lpf_cutoff_hz)
            prev_phase_tf: str | None = None
            for i, phase in enumerate(phases):
                if phase != prev_phase_tf:
                    filt_tf.reset()
                    prev_phase_tf = phase
                target_filtered[i] = float(
                    filt_tf.step(np.array([target_friction_raw[i]]), t=float(i) / max(config.sample_hz, 1))[0]
                )
            target_friction = target_filtered
        else:
            target_friction = target_friction_raw

        dq_motor = dq_filtered_motor
        weights = np.full(n_rows, _motor_weight(config, motor_name), dtype=float)

        # Drop low-velocity samples (reversal transients and zero-crossing noise).
        if config.min_vel_rad_s > 0.0:
            mask = np.abs(dq_motor) >= config.min_vel_rad_s
            n_trimmed = int(np.sum(~mask))
            if n_trimmed:
                logger.debug(
                    "Motor %s: trimmed %d/%d samples with |dq| < %.3f rad/s",
                    motor_name, n_trimmed, len(dq_motor), config.min_vel_rad_s,
                )
            dq_motor = dq_motor[mask]
            target_friction = target_friction[mask]
            gravity_proxy = gravity_proxy[mask]
            weights = weights[mask]
            if len(dq_motor) < 10:
                logger.warning(
                    "Motor %s: only %d samples remain after velocity trim; skipping fit",
                    motor_name, len(dq_motor),
                )
                continue

        fit_a = _fit_model_a(
            dq_motor,
            gravity_proxy,
            target_friction,
            weights,
            prior=_FRICTION_PRIOR,
            regularization_weight=config.regularization_weight,
        )
        fit_b = _fit_model_b(
            dq_motor,
            gravity_proxy,
            target_friction,
            weights,
            prior=_FRICTION_PRIOR,
            regularization_weight=config.regularization_weight,
            delta_max=config.stribeck_delta_max,
        )
        selected_model = _choose_model(fit_a, fit_b, model_selection, config.auto_select_r2_margin)

        models_entry: dict[str, Any] = {
            fit_a.model_name: {**fit_a.parameters, "rmse": fit_a.rmse, "mae": fit_a.mae, "r2": fit_a.r2},
            fit_b.model_name: {**fit_b.parameters, "rmse": fit_b.rmse, "mae": fit_b.mae, "r2": fit_b.r2},
        }

        per_motor[motor_name] = {
            "selected_model": selected_model,
            "weight": float(_motor_weight(config, motor_name)),
            "models": models_entry,
        }

    payload = {
        "robot_id": robot.id,
        "robot_type": robot_type,
        "selected_model": model_id,
        "default_model": DEFAULT_FRICTION_MODEL,
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "acquisition": {
            "sweep_speeds_deg_s": config.sweep_speeds_deg_s,
            "control_hz": config.control_hz,
            "sample_hz": config.sample_hz,
            "midpoint_move_s": config.midpoint_move_s,
            "settle_s": config.settle_s,
            "max_sweep_span_deg": config.max_sweep_span_deg,
            "min_sweep_span_deg": config.min_sweep_span_deg,
        },
        "per_motor": per_motor,
        "friction_parameters": per_motor,
        "models": [MODEL_A_NAME, MODEL_B_NAME],
        "raw_data_path": str(raw_csv_path) if raw_csv_path is not None else None,
    }
    return payload


def _collect_sinusoidal_segment(
    robot: Robot,
    motor_name: str,
    freq_hz: float,
    amplitude_deg: float,
    n_cycles: int,
    config: SOFrictionCalibrationConfig,
    rows: list[dict],
    start_positions: dict[str, float],
) -> None:
    """Command sinusoidal position on one motor and record telemetry.

    Other motors hold at their start positions.  Position is commanded as:
        q(t) = start + amplitude * sin(2π * freq * t)

    Samples are appended to *rows* in the same format as _collect_segment.
    """
    sample_period = 1.0 / max(config.sample_hz, 1)
    command_period = 1.0 / max(config.control_hz, 1)
    duration_s = n_cycles / max(freq_hz, 1e-3)
    q_mid = float(start_positions[motor_name])
    phase_name = f"{motor_name}:sinusoidal:{freq_hz:.2f}hz:{amplitude_deg:.1f}deg"

    logger.info(
        "Backlash sweep %s: %.2f Hz, %.1f deg amplitude, %d cycles (%.1f s)",
        motor_name, freq_hz, amplitude_deg, n_cycles, duration_s,
    )

    start_time = time.perf_counter()
    next_cmd_t = start_time
    next_sample_t = start_time

    while True:
        now = time.perf_counter()
        elapsed = now - start_time

        if now >= next_sample_t:
            telemetry = _read_telemetry(robot)
            row: dict = {
                "phase": phase_name,
                "motor": motor_name,
                "direction": "sinusoidal",
                "target_velocity_deg_s": 0.0,
                "target_span_deg": amplitude_deg,
                "elapsed_s": float(elapsed),
            }
            for m in robot.bus.motors:
                row[f"pos_{m}"] = float(telemetry["position"][m])
                row[f"vel_{m}"] = float(telemetry["velocity"][m])
                row[f"current_raw_{m}"] = float(telemetry["current_raw"][m])
                row[f"load_raw_{m}"] = float(telemetry["load_raw"][m])
            rows.append(row)
            next_sample_t += sample_period

        if elapsed >= duration_s:
            break

        if now >= next_cmd_t:
            q_cmd = q_mid + amplitude_deg * np.sin(2.0 * np.pi * freq_hz * elapsed)
            goals = {m: float(start_positions[m]) for m in robot.bus.motors}
            goals[motor_name] = q_cmd
            robot.bus.sync_write("Goal_Position", goals)
            next_cmd_t += command_period

        precise_sleep(max(min(next_cmd_t, next_sample_t) - time.perf_counter(), 0.0))

    # Return to midpoint.
    robot.bus.sync_write("Goal_Position", {m: float(start_positions[m]) for m in robot.bus.motors})


def run_dynamic_calibration(cfg: SOFrictionCalibrationConfig) -> Path:
    robot = make_robot_from_config(cfg.robot)

    if not isinstance(robot, SOFollower):
        raise TypeError("SO friction calibration currently supports SO follower robots only")

    robot_type = cfg.robot.type

    # Build dynamics model once — reused for real-time Rerun logging and fitting.
    urdf_path = get_default_urdf_path(robot_type)
    dynamics_model = SOArmDynamicsModel(urdf_path=urdf_path, robot_type=robot_type, use_symbolic=False)

    _fresh_rerun = False
    if cfg.visualize:
        try:
            from lerobot.utils.rerun_visualization import init_rerun
            _fresh_rerun = init_rerun(session_name="so_friction_calibration")
            logger.info("Rerun viewer %s for calibration visualisation", "spawned" if _fresh_rerun else "reused")
        except Exception:
            logger.warning("rerun not installed; visualize=True has no effect")

    robot.connect(calibrate=False)
    try:
        if robot.calibration_fpath is None or not robot.calibration_fpath.is_file() or not robot.is_calibrated:
            logger.info("Standard calibration missing or outdated for robot.id=%s; running base calibration first.", robot.id)
            robot.calibrate()

        motor_order = list(robot.bus.motors)
        if cfg.visualize and _fresh_rerun:
            try:
                from lerobot.utils.rerun_visualization import send_so_arm_blueprint
                send_so_arm_blueprint(motor_names=motor_order)
            except Exception:
                pass
        logger.info(
            "Signal pipeline: complementary+lpf cutoff=%s Hz  min_vel=%.3f rad/s  regularization=%.2f",
            cfg.lpf_cutoff_hz, cfg.min_vel_rad_s, cfg.regularization_weight,
        )
        on_sample = _make_sweep_rerun_logger(
            dynamics_model, motor_order, robot_type, cfg.lpf_cutoff_hz
        )

        robot.bus.enable_torque()
        _ensure_position_mode(robot)
        midpoint = _midpoint_target_deg(robot)
        _smooth_move_to(robot, midpoint, duration_s=cfg.midpoint_move_s, fps=cfg.control_hz)

        rows: list[dict[str, Any]] = []
        for motor_name in robot.bus.motors:
            span_deg = _safe_span_deg(robot, motor_name, cfg, midpoint_deg=midpoint[motor_name])
            for sweep_speed in cfg.sweep_speeds_deg_s:
                for direction_label, direction in ("positive", 1.0), ("negative", -1.0):
                    logger.info(
                        "Sweeping %s at %.2f deg/s (%s, span %.2f deg)",
                        motor_name,
                        sweep_speed,
                        direction_label,
                        span_deg,
                    )
                    _collect_segment(
                        robot=robot,
                        motor_name=motor_name,
                        target_velocity_deg_s=direction * float(sweep_speed),
                        target_span_deg=span_deg,
                        config=cfg,
                        phase_name=f"{motor_name}:{direction_label}:{sweep_speed:.2f}",
                        rows=rows,
                        direction_label=direction_label,
                        on_sample=on_sample,
                    )
                    _smooth_move_to(robot, midpoint, duration_s=cfg.midpoint_move_s, fps=cfg.control_hz)
                    precise_sleep(cfg.settle_s)

        # Save raw sweep data immediately after collection with a timestamp so
        # each run keeps its own file even if fitting fails later.
        run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        raw_csv_dir = Path(cfg.output_dir) if cfg.output_dir is not None else robot.calibration_dir
        raw_csv_dir.mkdir(parents=True, exist_ok=True)
        raw_csv_path = raw_csv_dir / f"{robot.id}_dynamics_sweeps_{run_ts}.csv"
        if rows:
            with raw_csv_path.open("w", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            logger.info("Raw sweep data saved to %s", raw_csv_path)
        else:
            raw_csv_path = None

        payload = _build_payload(robot, cfg, rows, cfg.model_selection, raw_csv_path, robot_type, dynamics_model)

        calibration_path = save_dynamics_calibration_payload(
            payload,
            robot_id=robot.id,
            calibration_dir=robot.calibration_dir if cfg.output_dir is None else cfg.output_dir,
        )
        logger.info("Saved dynamics calibration to %s", calibration_path)
        return calibration_path
    finally:
        try:
            _ensure_position_mode(robot)
            robot.bus.enable_torque()
        except Exception:
            logger.exception("Failed to restore motor state after calibration")
        robot.disconnect()
