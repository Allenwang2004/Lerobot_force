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
Record two user-defined poses and replay a repetitive A->B->A pattern while
streaming and plotting per-servo current in mA.

Workflow:
1. User manually places arm at pose A and presses ENTER to record.
2. User manually places arm at pose B and presses ENTER to record.
3. Script gently ramps from current position to pose A over 3 seconds.
4. Script replays A->B->A for the configured number of cycles.
5. During replay, current is printed, plotted, and saved to CSV.

Example:
    python examples/hil/so_arm_replay_two_pose_current.py \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=follower_yellow_1 \
      --initial_move_duration_s=3.0 \
      --repeat_count=10 \
      --move_duration_s=2.0
"""

import csv
import json
import signal
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from lerobot.configs import parser
from lerobot.motors.encoding_utils import decode_sign_magnitude
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.robot_utils import precise_sleep


# Default gear ratio configurations for known robots
SO101_LEADER_GEAR_RATIOS = {
    "motor_1": 191,    # Base / Shoulder Pan
    "motor_2": 345,    # Shoulder Lift
    "motor_3": 191,    # Elbow Flex
    "motor_4": 147,    # Wrist Flex
    "motor_5": 147,    # Wrist Roll
    "motor_6": 147,    # Gripper
    # Also support descriptive names used by SO101 bus configs
    "shoulder_pan": 191,
    "shoulder_lift": 345,
    "elbow_flex": 191,
    "wrist_flex": 147,
    "wrist_roll": 147,
    "gripper": 147,
}

SO101_FOLLOWER_GEAR_RATIOS = {
    "motor_1": 345,    # All motors have 1/345 gearing
    "motor_2": 345,
    "motor_3": 345,
    "motor_4": 345,
    "motor_5": 345,
    "motor_6": 345,
    # Also support descriptive names used by SO101 follower
    "shoulder_pan": 345,
    "shoulder_lift": 345,
    "elbow_flex": 345,
    "wrist_flex": 345,
    "wrist_roll": 345,
    "gripper": 345,
}


@dataclass
class TwoPoseReplayCurrentConfig:
    robot: SO101FollowerConfig

    # Number of full cycles. One cycle is A->B->A.
    repeat_count: int = 5
    # Duration for the initial gentle ramp from current position to pose A.
    initial_move_duration_s: float = 3.0
    # Duration for each move segment (A->B or B->A).
    move_duration_s: float = 2.0
    # Hold time at endpoints before changing direction.
    settle_time_s: float = 0.5
    # Motor command rate during replay.
    control_fps: int = 50
    # Current sampling rate.
    sample_fps: int = 30
    # Feetech STS3215 conversion factor from raw register units to mA.
    current_raw_to_ma: float = 6.5
    # Motor torque constant (mNm/A) for Feetech STS3215 servos.
    torque_constant_mNm_per_A: float = 31.8
    # Gear ratios per motor. Maps motor name to gear ratio.
    # If not specified, automatically detected from teleop type (so101_leader or so101_follower).
    # Can be overridden with custom values via CLI, e.g.:
    #   --gear_ratios='{"motor_1": 191, "motor_2": 345, ...}'
    gear_ratios: dict[str, float] = None  # type: ignore
    # Enable torque calculation and logging.
    calculate_torque: bool = True
    # Optional path to torque proxy calibration artifact JSON.
    calibration_path: Path | None = None
    # If calibration_path is None, auto-load latest artifact in current directory.
    auto_load_calibration: bool = True
    # Apply bias/stiction/viscous correction to compute torque proxy.
    use_calibrated_torque_proxy: bool = True
    # CSV output path. If omitted, a timestamped file is created in the current directory.
    csv_path: Path | None = None
    # Print extra telemetry (load and position error vs commanded position).
    sanity_print: bool = True
    # Show a live current graph.
    plot_current: bool = True
    # Show a live torque graph.
    plot_torque: bool = True
    # Time window shown in the graph, in seconds.
    plot_window_s: float = 30.0
    # Disable torque before disconnect.
    disable_torque_on_exit: bool = True
    # Keep False to skip interactive calibration if a saved robot calibration exists.
    calibrate_on_connect: bool = True
    # If enabled, compute a sign-agreement report to assess whether raw current
    # appears directional vs velocity/load during motion.
    direction_validation_mode: bool = False
    # Joint to evaluate for directionality report.
    direction_eval_joint: str = "shoulder_pan"
    # Ignore near-zero velocity samples in direction statistics.
    direction_velocity_threshold: float = 0.5


@parser.wrap()
def replay_two_pose_current(cfg: TwoPoseReplayCurrentConfig) -> None:
    if cfg.repeat_count < 1:
        raise ValueError("repeat_count must be >= 1")
    if cfg.initial_move_duration_s <= 0:
        raise ValueError("initial_move_duration_s must be > 0")
    if cfg.move_duration_s <= 0:
        raise ValueError("move_duration_s must be > 0")
    if cfg.control_fps <= 0 or cfg.sample_fps <= 0:
        raise ValueError("control_fps and sample_fps must be > 0")
    if cfg.direction_velocity_threshold < 0:
        raise ValueError("direction_velocity_threshold must be >= 0")

    should_stop = False

    def _request_stop(_signum, _frame):
        nonlocal should_stop
        should_stop = True

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    def _resolve_calibration_path() -> Path | None:
        if cfg.calibration_path is not None:
            return cfg.calibration_path
        if not cfg.auto_load_calibration:
            return None
        candidates = sorted(Path.cwd().glob("so_arm_torque_calibration_*.json"))
        if not candidates:
            return None
        latest = candidates[-1]
        try:
            with latest.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as e:
            print(f"Failed to inspect calibration file '{latest}': {e}")
            return None

        teleop_type = str(payload.get("teleop_type", "")).lower()
        if teleop_type not in {"so101_follower", "so100_follower"}:
            print(
                f"Skipping auto-loaded torque calibration '{latest.name}' because it was recorded for "
                f"'{teleop_type or 'unknown'}', not follower hardware. Pass --calibration-path explicitly to override."
            )
            return None

        return latest

    def _load_calibration(motor_names: list[str]) -> dict[str, dict[str, Any]] | None:
        calibration_path = _resolve_calibration_path()
        if calibration_path is None:
            return None
        if not calibration_path.exists():
            print(f"Calibration file not found: {calibration_path}")
            return None

        try:
            with calibration_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as e:
            print(f"Failed to load calibration file '{calibration_path}': {e}")
            return None

        per_motor = payload.get("per_motor", {})
        calibration: dict[str, dict[str, Any]] = {}
        missing = []
        for name in motor_names:
            if name not in per_motor:
                missing.append(name)
                continue
            entry = per_motor[name]
            calibration[name] = {
                "bias_raw": float(entry.get("bias_raw", 0.0)),
                "stiction_raw": float(entry.get("stiction_raw", 0.0)),
                "viscous_raw_per_unit_s": float(entry.get("viscous_raw_per_unit_s", 0.0)),
                "efficiency_scale": float(entry.get("efficiency_scale", 1.0)),
                "gravity_q_bins": [float(x) for x in entry.get("gravity_q_bins", [])],
                "gravity_i_even_bins": [float(x) for x in entry.get("gravity_i_even_bins", [])],
            }

        if missing:
            print(f"Calibration missing motors: {missing}. Those motors will use raw torque.")

        print(f"Loaded calibration from: {calibration_path.resolve()}")
        return calibration

    def _apply_current_correction(
        raw_current: float,
        position: float,
        velocity: float,
        coeffs: dict[str, Any],
    ) -> float:
        def _interp_gravity(q: float, q_bins: list[float], i_bins: list[float]) -> float:
            if len(q_bins) < 2 or len(i_bins) < 2 or len(q_bins) != len(i_bins):
                return 0.0
            if q <= q_bins[0]:
                return i_bins[0]
            if q >= q_bins[-1]:
                return i_bins[-1]

            for idx in range(1, len(q_bins)):
                if q <= q_bins[idx]:
                    q0 = q_bins[idx - 1]
                    q1 = q_bins[idx]
                    i0 = i_bins[idx - 1]
                    i1 = i_bins[idx]
                    denom = max(q1 - q0, 1e-9)
                    alpha = (q - q0) / denom
                    return (1.0 - alpha) * i0 + alpha * i1
            return i_bins[-1]

        bias = coeffs["bias_raw"]
        stiction = coeffs["stiction_raw"]
        viscous = coeffs["viscous_raw_per_unit_s"]
        gravity = _interp_gravity(position, coeffs.get("gravity_q_bins", []), coeffs.get("gravity_i_even_bins", []))

        corrected = raw_current - bias - gravity - (viscous * velocity)
        magnitude = abs(corrected)
        if magnitude <= stiction:
            return 0.0
        return (magnitude - stiction) * (1.0 if corrected >= 0 else -1.0)

    robot = SO101Follower(cfg.robot)
    robot.connect(calibrate=cfg.calibrate_on_connect)

    # Auto-detect gear ratios based on teleop type if not provided
    if cfg.gear_ratios is None:
        robot_type = getattr(cfg.robot, "type", "").lower()
        if "follower" in robot_type:
            cfg.gear_ratios = SO101_FOLLOWER_GEAR_RATIOS.copy()
            print("Auto-loaded SO101 follower gear ratios")
        elif "leader" in robot_type:
            cfg.gear_ratios = SO101_LEADER_GEAR_RATIOS.copy()
            print("Auto-loaded SO101 leader gear ratios")
        else:
            cfg.gear_ratios = SO101_FOLLOWER_GEAR_RATIOS.copy()
            print(f"Robot type '{robot_type}' not recognized, using SO101 follower defaults (all 345:1)")
    
    # Helper function to get gear ratio for a motor (with fallback)
    def _get_gear_ratio(motor_name: str) -> float:
        if motor_name in cfg.gear_ratios:
            return cfg.gear_ratios[motor_name]
        # Fallback: use a sensible default based on motor position
        print(f"Warning: no gear ratio found for {motor_name}, using default 345")
        return 345.0

    csv_file = None
    csv_writer = None
    plot_fig = None
    plot_ax_current = None
    plot_ax_torque = None
    plot_lines_current = {}
    plot_lines_torque = {}
    plot_times = deque()
    plot_currents = {}
    plot_torques = {}
    calibration = None
    sample_prev_pos = None
    sample_prev_t = None
    direction_eval_joint = cfg.direction_eval_joint
    direction_stats = {
        "samples_total": 0,
        "samples_moving": 0,
        "curr_raw_min": float("inf"),
        "curr_raw_max": float("-inf"),
        "curr_s15_min": float("inf"),
        "curr_s15_max": float("-inf"),
        "vel_compared_unsigned": 0,
        "vel_agree_unsigned": 0,
        "vel_compared_signed15": 0,
        "vel_agree_signed15": 0,
        "load_compared_unsigned": 0,
        "load_agree_unsigned": 0,
        "load_compared_signed15": 0,
        "load_agree_signed15": 0,
    }

    def _sign(x: float) -> int:
        if x > 0:
            return 1
        if x < 0:
            return -1
        return 0

    def _percent(numer: int, denom: int) -> float:
        if denom <= 0:
            return 0.0
        return 100.0 * float(numer) / float(denom)

    def _infer_sign(load_raw: float | None, velocity: float) -> int:
        load_sign = _sign(load_raw) if load_raw is not None else 0
        if load_sign != 0:
            return load_sign
        return _sign(velocity)

    def _enable_hold_torque(bus) -> None:
        for motor_name in bus.motors:
            bus.write("Torque_Enable", motor_name, 1, num_retry=2)
            try:
                bus.write("Lock", motor_name, 1, num_retry=2)
            except ConnectionError:
                pass

    def _disable_hold_torque(bus) -> None:
        for motor_name in bus.motors:
            try:
                bus.write("Torque_Enable", motor_name, 0, num_retry=2)
            except ConnectionError:
                pass
            try:
                bus.write("Lock", motor_name, 0, num_retry=2)
            except ConnectionError:
                pass

    def _interpolate_pose(pose_start: dict[str, float], pose_end: dict[str, float], alpha: float) -> dict[str, float]:
        return {
            name: (1.0 - alpha) * float(pose_start[name]) + alpha * float(pose_end[name])
            for name in pose_start
        }

    def _sample_and_log(
        bus,
        motor_names: list[str],
        elapsed_s: float,
        cycle_idx: int,
        phase: str,
        phase_t_s: float,
        target_pose: dict[str, float],
    ) -> None:
        nonlocal sample_prev_pos, sample_prev_t

        now = time.perf_counter()
        currents_raw = bus.sync_read("Present_Current", normalize=False)
        currents_ma = {name: float(currents_raw[name]) * cfg.current_raw_to_ma for name in motor_names}

        present_pos = bus.sync_read("Present_Position")
        if sample_prev_pos is None or sample_prev_t is None:
            velocities = {name: 0.0 for name in motor_names}
        else:
            dt = max(now - sample_prev_t, 1e-6)
            velocities = {
                name: (float(present_pos[name]) - float(sample_prev_pos[name])) / dt
                for name in motor_names
            }
        sample_prev_pos = present_pos
        sample_prev_t = now
        
        torques_mNm = {}
        if cfg.calculate_torque:
            torques_mNm = {
                name: (currents_ma[name] / 1000.0) * cfg.torque_constant_mNm_per_A * _get_gear_ratio(name)
                for name in motor_names
            }

        loads_raw = {}
        pos_error = {}
        if cfg.sanity_print or cfg.direction_validation_mode or cfg.calculate_torque:
            loads_raw = bus.sync_read("Present_Load", normalize=False)

        signed_current_raw = {}
        signed_current_ma = {}
        signed_torque_mNm = {}
        signed_cal_current_raw = {}
        signed_cal_torque_mNm = {}

        for name in motor_names:
            sign = _infer_sign(loads_raw.get(name, 0.0), velocities[name])
            signed_current_raw[name] = abs(float(currents_raw[name])) * sign
            signed_current_ma[name] = signed_current_raw[name] * cfg.current_raw_to_ma
            if cfg.calculate_torque:
                signed_torque_mNm[name] = (
                    (signed_current_ma[name] / 1000.0) * cfg.torque_constant_mNm_per_A * _get_gear_ratio(name)
                )

        cal_current_raw = {}
        cal_torque_mNm = {}
        if cfg.calculate_torque and cfg.use_calibrated_torque_proxy and calibration is not None:
            for name in motor_names:
                coeffs = calibration.get(name)
                if coeffs is None:
                    continue
                corrected_raw = _apply_current_correction(
                    float(currents_raw[name]),
                    float(present_pos[name]),
                    velocities[name],
                    coeffs,
                )
                cal_current_raw[name] = corrected_raw
                eff = coeffs.get("efficiency_scale", 1.0)
                cal_torque_mNm[name] = (
                    (corrected_raw * cfg.current_raw_to_ma / 1000.0)
                    * cfg.torque_constant_mNm_per_A
                    * _get_gear_ratio(name)
                    * eff
                )
                sign = _infer_sign(loads_raw.get(name, 0.0), velocities[name])
                signed_cal_current_raw[name] = abs(float(corrected_raw)) * sign
                signed_cal_torque_mNm[name] = abs(cal_torque_mNm[name]) * sign

        if cfg.direction_validation_mode:
            eval_current_raw = float(currents_raw[direction_eval_joint])
            eval_current_s15 = float(decode_sign_magnitude(int(eval_current_raw), 15))
            eval_velocity = float(velocities[direction_eval_joint])
            eval_load = float(loads_raw.get(direction_eval_joint, 0.0))

            direction_stats["samples_total"] += 1
            if abs(eval_velocity) >= cfg.direction_velocity_threshold:
                direction_stats["samples_moving"] += 1

            direction_stats["curr_raw_min"] = min(direction_stats["curr_raw_min"], eval_current_raw)
            direction_stats["curr_raw_max"] = max(direction_stats["curr_raw_max"], eval_current_raw)
            direction_stats["curr_s15_min"] = min(direction_stats["curr_s15_min"], eval_current_s15)
            direction_stats["curr_s15_max"] = max(direction_stats["curr_s15_max"], eval_current_s15)

            s_vel = _sign(eval_velocity)
            s_load = _sign(eval_load)
            s_cur_u = _sign(eval_current_raw)
            s_cur_s15 = _sign(eval_current_s15)

            if s_vel != 0:
                if s_cur_u != 0:
                    direction_stats["vel_compared_unsigned"] += 1
                    if s_cur_u == s_vel:
                        direction_stats["vel_agree_unsigned"] += 1
                if s_cur_s15 != 0:
                    direction_stats["vel_compared_signed15"] += 1
                    if s_cur_s15 == s_vel:
                        direction_stats["vel_agree_signed15"] += 1

            if s_load != 0:
                if s_cur_u != 0:
                    direction_stats["load_compared_unsigned"] += 1
                    if s_cur_u == s_load:
                        direction_stats["load_agree_unsigned"] += 1
                if s_cur_s15 != 0:
                    direction_stats["load_compared_signed15"] += 1
                    if s_cur_s15 == s_load:
                        direction_stats["load_agree_signed15"] += 1

        if cfg.sanity_print:
            present_pos = bus.sync_read("Present_Position")
            pos_error = {name: float(present_pos[name]) - float(target_pose[name]) for name in motor_names}

        base_msg = " | ".join(
            f"{name}: {currents_ma[name]:8.2f} mA (raw={int(currents_raw[name]):5d})" for name in motor_names
        )
        if cfg.calculate_torque:
            torque_msg = " | ".join(
                f"{name}: {torques_mNm[name]:8.2f} mNm"
                for name in motor_names
            )
            base_msg = f"{base_msg} || torque: {torque_msg}"
            signed_torque_msg = " | ".join(
                f"{name}: {signed_torque_mNm[name]:8.2f} mNm"
                for name in motor_names
            )
            base_msg = f"{base_msg} || signed_torque: {signed_torque_msg}"
            if cfg.use_calibrated_torque_proxy and cal_torque_mNm:
                cal_msg = " | ".join(
                    f"{name}: {cal_torque_mNm.get(name, torques_mNm[name]):8.2f} mNm"
                    for name in motor_names
                )
                base_msg = f"{base_msg} || cal_torque: {cal_msg}"
                signed_cal_msg = " | ".join(
                    f"{name}: {signed_cal_torque_mNm.get(name, signed_torque_mNm[name]):8.2f} mNm"
                    for name in motor_names
                )
                base_msg = f"{base_msg} || signed_cal_torque: {signed_cal_msg}"
        if cfg.sanity_print:
            sanity_msg = " | ".join(
                f"{name}: load={int(loads_raw[name]):5d}, err={pos_error[name]:8.3f}" for name in motor_names
            )
            base_msg = f"{base_msg} || {sanity_msg}"
        if cfg.direction_validation_mode:
            eval_current_raw = float(currents_raw[direction_eval_joint])
            eval_current_s15 = float(decode_sign_magnitude(int(eval_current_raw), 15))
            eval_velocity = float(velocities[direction_eval_joint])
            eval_load = float(loads_raw.get(direction_eval_joint, 0.0))
            dir_msg = (
                f"joint={direction_eval_joint}"
                f" i_raw={eval_current_raw:7.1f}"
                f" i_s15={eval_current_s15:7.1f}"
                f" vel={eval_velocity:8.3f}"
                f" load={eval_load:7.1f}"
            )
            base_msg = f"{base_msg} || dir: {dir_msg}"

        print(f"t={elapsed_s:7.3f}s | cycle={cycle_idx:02d} phase={phase:<6} phase_t={phase_t_s:6.3f}s | {base_msg}")

        assert csv_writer is not None
        row = {
            "time_s": elapsed_s,
            "cycle": cycle_idx,
            "phase": phase,
            "phase_t_s": phase_t_s,
        }
        for name in motor_names:
            row[f"{name}_current_raw"] = int(currents_raw[name])
            row[f"{name}_current_ma"] = currents_ma[name]
            row[f"{name}_signed_current_raw"] = signed_current_raw[name]
            row[f"{name}_signed_current_ma"] = signed_current_ma[name]
            if cfg.calculate_torque:
                row[f"{name}_torque_mNm"] = torques_mNm[name]
                row[f"{name}_signed_torque_mNm"] = signed_torque_mNm[name]
                if cfg.use_calibrated_torque_proxy:
                    row[f"{name}_cal_current_raw"] = cal_current_raw.get(name, float(currents_raw[name]))
                    row[f"{name}_cal_torque_mNm"] = cal_torque_mNm.get(name, torques_mNm[name])
                    row[f"{name}_signed_cal_current_raw"] = signed_cal_current_raw.get(
                        name, signed_current_raw[name]
                    )
                    row[f"{name}_signed_cal_torque_mNm"] = signed_cal_torque_mNm.get(
                        name, signed_torque_mNm[name]
                    )
            if cfg.sanity_print:
                row[f"{name}_load_raw"] = int(loads_raw[name])
                row[f"{name}_pos_err"] = pos_error[name]
        if cfg.direction_validation_mode:
            eval_current_raw = float(currents_raw[direction_eval_joint])
            row["direction_eval_joint"] = direction_eval_joint
            row["direction_eval_current_raw"] = eval_current_raw
            row["direction_eval_current_signed15_raw"] = float(decode_sign_magnitude(int(eval_current_raw), 15))
            row["direction_eval_velocity"] = float(velocities[direction_eval_joint])
            row["direction_eval_load_raw"] = float(loads_raw.get(direction_eval_joint, 0.0))
        csv_writer.writerow(row)

        if cfg.plot_current or (cfg.calculate_torque and cfg.plot_torque):
            plot_times.append(elapsed_s)
            
            if cfg.plot_current:
                for name in motor_names:
                    plot_currents[name].append(currents_ma[name])
            
            if cfg.calculate_torque and cfg.plot_torque:
                for name in motor_names:
                    if cfg.use_calibrated_torque_proxy and calibration is not None:
                        plot_value = signed_cal_torque_mNm.get(name, signed_torque_mNm[name])
                    else:
                        plot_value = signed_torque_mNm[name]
                    plot_torques[name].append(plot_value)

            # Manage rolling window
            while plot_times and (plot_times[-1] - plot_times[0]) > cfg.plot_window_s:
                plot_times.popleft()
                if cfg.plot_current:
                    for name in motor_names:
                        plot_currents[name].popleft()
                if cfg.calculate_torque and cfg.plot_torque:
                    for name in motor_names:
                        plot_torques[name].popleft()

            if plot_times:
                times = list(plot_times)
                
                # Update current plot
                if cfg.plot_current and plot_ax_current is not None:
                    for name in motor_names:
                        plot_lines_current[name].set_data(times, list(plot_currents[name]))

                    xmin = max(0.0, times[-1] - cfg.plot_window_s)
                    xmax = max(cfg.plot_window_s, times[-1])
                    plot_ax_current.set_xlim(xmin, xmax)

                    all_values = [value for series in plot_currents.values() for value in series]
                    if all_values:
                        ymin = min(all_values)
                        ymax = max(all_values)
                        span = max(1.0, ymax - ymin)
                        plot_ax_current.set_ylim(ymin - 0.1 * span, ymax + 0.1 * span)
                
                # Update torque plot
                if cfg.calculate_torque and cfg.plot_torque and plot_ax_torque is not None:
                    for name in motor_names:
                        plot_lines_torque[name].set_data(times, list(plot_torques[name]))

                    xmin = max(0.0, times[-1] - cfg.plot_window_s)
                    xmax = max(cfg.plot_window_s, times[-1])
                    plot_ax_torque.set_xlim(xmin, xmax)

                    all_values = [value for series in plot_torques.values() for value in series]
                    if all_values:
                        ymin = min(all_values)
                        ymax = max(all_values)
                        span = max(1.0, ymax - ymin)
                        plot_ax_torque.set_ylim(ymin - 0.1 * span, ymax + 0.1 * span)

                assert plot_fig is not None
                plot_fig.canvas.draw_idle()
                plt.pause(0.001)

    def _run_segment(
        bus,
        motor_names: list[str],
        cycle_idx: int,
        phase: str,
        pose_start: dict[str, float],
        pose_end: dict[str, float],
        run_start_t: float,
    ) -> bool:
        nonlocal should_stop

        command_period = 1.0 / cfg.control_fps
        sample_period = 1.0 / cfg.sample_fps

        seg_start = time.perf_counter()
        next_cmd_t = seg_start
        next_sample_t = seg_start
        target_pose = pose_start

        while not should_stop:
            now = time.perf_counter()
            seg_t = now - seg_start
            if seg_t >= cfg.move_duration_s:
                break

            if now >= next_cmd_t:
                alpha = min(seg_t / cfg.move_duration_s, 1.0)
                target_pose = _interpolate_pose(pose_start, pose_end, alpha)
                bus.sync_write("Goal_Position", target_pose)
                next_cmd_t += command_period

            if now >= next_sample_t:
                elapsed_s = now - run_start_t
                _sample_and_log(bus, motor_names, elapsed_s, cycle_idx, phase, seg_t, target_pose)
                next_sample_t += sample_period

            next_event_t = min(next_cmd_t, next_sample_t)
            precise_sleep(max(next_event_t - time.perf_counter(), 0.0))

        bus.sync_write("Goal_Position", pose_end)
        return not should_stop

    def _run_settle(bus, motor_names: list[str], cycle_idx: int, phase: str, hold_pose: dict[str, float], run_start_t: float):
        nonlocal should_stop

        if cfg.settle_time_s <= 0:
            return

        command_period = 1.0 / cfg.control_fps
        sample_period = 1.0 / cfg.sample_fps

        settle_start = time.perf_counter()
        next_cmd_t = settle_start
        next_sample_t = settle_start

        while not should_stop:
            now = time.perf_counter()
            settle_t = now - settle_start
            if settle_t >= cfg.settle_time_s:
                break

            if now >= next_cmd_t:
                bus.sync_write("Goal_Position", hold_pose)
                next_cmd_t += command_period

            if now >= next_sample_t:
                elapsed_s = now - run_start_t
                _sample_and_log(bus, motor_names, elapsed_s, cycle_idx, phase, settle_t, hold_pose)
                next_sample_t += sample_period

            next_event_t = min(next_cmd_t, next_sample_t)
            precise_sleep(max(next_event_t - time.perf_counter(), 0.0))

    try:
        bus = robot.bus  # type: ignore[attr-defined]
        motor_names = list(bus.motors)
        if direction_eval_joint not in motor_names:
            print(
                f"Direction eval joint '{direction_eval_joint}' not found. "
                f"Using '{motor_names[0]}' instead."
            )
            direction_eval_joint = motor_names[0]
        calibration = _load_calibration(motor_names)

        csv_path = cfg.csv_path
        if csv_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            csv_path = Path(f"so_arm_replay_two_pose_current_{timestamp}.csv")

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="")
        fieldnames = ["time_s", "cycle", "phase", "phase_t_s"]
        fieldnames += [f"{name}_current_raw" for name in motor_names]
        fieldnames += [f"{name}_current_ma" for name in motor_names]
        fieldnames += [f"{name}_signed_current_raw" for name in motor_names]
        fieldnames += [f"{name}_signed_current_ma" for name in motor_names]
        if cfg.calculate_torque:
            fieldnames += [f"{name}_torque_mNm" for name in motor_names]
            fieldnames += [f"{name}_signed_torque_mNm" for name in motor_names]
            if cfg.use_calibrated_torque_proxy:
                fieldnames += [f"{name}_cal_current_raw" for name in motor_names]
                fieldnames += [f"{name}_cal_torque_mNm" for name in motor_names]
                fieldnames += [f"{name}_signed_cal_current_raw" for name in motor_names]
                fieldnames += [f"{name}_signed_cal_torque_mNm" for name in motor_names]
        if cfg.sanity_print:
            fieldnames += [f"{name}_load_raw" for name in motor_names]
            fieldnames += [f"{name}_pos_err" for name in motor_names]
        if cfg.direction_validation_mode:
            fieldnames += [
                "direction_eval_joint",
                "direction_eval_current_raw",
                "direction_eval_current_signed15_raw",
                "direction_eval_velocity",
                "direction_eval_load_raw",
            ]
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

        print("Connected.")
        print("Move the arm to pose A, then press ENTER to record it.")
        _disable_hold_torque(bus)
        input("Record Pose A (press ENTER): ")
        pose_a = bus.sync_read("Present_Position")
        print("Pose A recorded.")

        print("Move the arm to pose B, then press ENTER to record it.")
        input("Record Pose B (press ENTER): ")
        pose_b = bus.sync_read("Present_Position")
        print("Pose B recorded.")

        print("\nSummary:")
        print(f"Initial gentle ramp to Pose A: {cfg.initial_move_duration_s:.3f}s")
        print(f"Repeat count (A->B->A cycles): {cfg.repeat_count}")
        print(f"Move duration per segment: {cfg.move_duration_s:.3f}s")
        print(f"Settle time at endpoints: {cfg.settle_time_s:.3f}s")
        print(f"Writing CSV to: {csv_path.resolve()}")
        if cfg.plot_current:
            print("Live current plot enabled.")
        if cfg.calculate_torque and cfg.use_calibrated_torque_proxy:
            if calibration is None:
                print("Calibrated torque proxy requested but no calibration loaded. Using raw torque only.")
            else:
                print("Calibrated torque proxy enabled.")
        if cfg.calculate_torque and cfg.plot_torque:
            if cfg.use_calibrated_torque_proxy and calibration is not None:
                print("Live torque plot enabled (signed calibrated torque).")
            else:
                print("Live torque plot enabled (signed torque).")
        if cfg.direction_validation_mode:
            print("Direction validation mode enabled.")
            print(f"Direction eval joint: {direction_eval_joint}")
            print(f"Velocity threshold: {cfg.direction_velocity_threshold:.3f}")
        print("Press ENTER to start replay pattern...")
        input()

        if cfg.plot_current or (cfg.calculate_torque and cfg.plot_torque):
            plt.ion()
            if cfg.plot_current and cfg.calculate_torque and cfg.plot_torque:
                # Create two subplots: current and torque
                plot_fig, (plot_ax_current, plot_ax_torque) = plt.subplots(2, 1, figsize=(12, 10))
                
                # Setup current plot
                plot_ax_current.set_title("Servo current in real time during A->B->A replay")
                plot_ax_current.set_xlabel("Time (s)")
                plot_ax_current.set_ylabel("Current (mA)")
                plot_ax_current.grid(True, alpha=0.3)
                for name in motor_names:
                    plot_currents[name] = deque()
                    (line,) = plot_ax_current.plot([], [], label=name, linewidth=2)
                    plot_lines_current[name] = line
                plot_ax_current.legend(loc="upper right")
                
                # Setup torque plot
                plot_ax_torque.set_title("Servo signed torque in real time during A->B->A replay")
                plot_ax_torque.set_xlabel("Time (s)")
                plot_ax_torque.set_ylabel("Signed Torque (mNm)")
                plot_ax_torque.grid(True, alpha=0.3)
                for name in motor_names:
                    plot_torques[name] = deque()
                    (line,) = plot_ax_torque.plot([], [], label=name, linewidth=2)
                    plot_lines_torque[name] = line
                plot_ax_torque.legend(loc="upper right")
            elif cfg.plot_current:
                # Only current plot
                plot_fig, plot_ax_current = plt.subplots(figsize=(10, 6))
                plot_ax_current.set_title("Servo current in real time during A->B->A replay")
                plot_ax_current.set_xlabel("Time (s)")
                plot_ax_current.set_ylabel("Current (mA)")
                plot_ax_current.grid(True, alpha=0.3)
                for name in motor_names:
                    plot_currents[name] = deque()
                    (line,) = plot_ax_current.plot([], [], label=name, linewidth=2)
                    plot_lines_current[name] = line
                plot_ax_current.legend(loc="upper right")
            else:
                # Only torque plot
                plot_fig, plot_ax_torque = plt.subplots(figsize=(10, 6))
                plot_ax_torque.set_title("Servo signed torque in real time during A->B->A replay")
                plot_ax_torque.set_xlabel("Time (s)")
                plot_ax_torque.set_ylabel("Signed Torque (mNm)")
                plot_ax_torque.grid(True, alpha=0.3)
                for name in motor_names:
                    plot_torques[name] = deque()
                    (line,) = plot_ax_torque.plot([], [], label=name, linewidth=2)
                    plot_lines_torque[name] = line
                plot_ax_torque.legend(loc="upper right")
            
            plt.show(block=False)

        _enable_hold_torque(bus)
        
        # Gentle ramp from current position to pose A before starting replay
        print("\nGently moving arm to Pose A...")
        current_pos = bus.sync_read("Present_Position")
        
        command_period = 1.0 / cfg.control_fps
        sample_period = 1.0 / cfg.sample_fps
        initial_start = time.perf_counter()
        next_cmd_t = initial_start
        next_sample_t = initial_start
        
        while True:
            now = time.perf_counter()
            init_t = now - initial_start
            if init_t >= cfg.initial_move_duration_s:
                break
            
            if now >= next_cmd_t:
                alpha = min(init_t / cfg.initial_move_duration_s, 1.0)
                intermediate_pose = _interpolate_pose(current_pos, pose_a, alpha)
                bus.sync_write("Goal_Position", intermediate_pose)
                next_cmd_t += command_period
            
            if now >= next_sample_t:
                next_sample_t += sample_period
            
            next_event_t = min(next_cmd_t, next_sample_t)
            precise_sleep(max(next_event_t - time.perf_counter(), 0.0))
        
        bus.sync_write("Goal_Position", pose_a)
        print("Pose A reached. Starting replay pattern...\n")
        
        run_start_t = time.perf_counter()
        for cycle_idx in range(1, cfg.repeat_count + 1):
            if should_stop:
                break

            print(f"\nCycle {cycle_idx}/{cfg.repeat_count}: A -> B")
            ok = _run_segment(bus, motor_names, cycle_idx, "A->B", pose_a, pose_b, run_start_t)
            if not ok:
                break

            _run_settle(bus, motor_names, cycle_idx, "hold_B", pose_b, run_start_t)
            if should_stop:
                break

            print(f"Cycle {cycle_idx}/{cfg.repeat_count}: B -> A")
            ok = _run_segment(bus, motor_names, cycle_idx, "B->A", pose_b, pose_a, run_start_t)
            if not ok:
                break

            _run_settle(bus, motor_names, cycle_idx, "hold_A", pose_a, run_start_t)

        print("\nReplay finished.")

        if cfg.direction_validation_mode:
            print("\nDirection validation summary:")
            print(f"- joint: {direction_eval_joint}")
            print(f"- total samples: {int(direction_stats['samples_total'])}")
            print(
                "- moving samples (|velocity| >= threshold): "
                f"{int(direction_stats['samples_moving'])}"
            )
            print(
                f"- current raw range: [{direction_stats['curr_raw_min']:.1f}, "
                f"{direction_stats['curr_raw_max']:.1f}]"
            )
            print(
                f"- current signed15 range: [{direction_stats['curr_s15_min']:.1f}, "
                f"{direction_stats['curr_s15_max']:.1f}]"
            )
            print(
                "- sign agreement with velocity (unsigned raw): "
                f"{direction_stats['vel_agree_unsigned']}/{direction_stats['vel_compared_unsigned']} "
                f"({_percent(direction_stats['vel_agree_unsigned'], direction_stats['vel_compared_unsigned']):.1f}%)"
            )
            print(
                "- sign agreement with velocity (signed15 decode): "
                f"{direction_stats['vel_agree_signed15']}/{direction_stats['vel_compared_signed15']} "
                f"({_percent(direction_stats['vel_agree_signed15'], direction_stats['vel_compared_signed15']):.1f}%)"
            )
            print(
                "- sign agreement with load (unsigned raw): "
                f"{direction_stats['load_agree_unsigned']}/{direction_stats['load_compared_unsigned']} "
                f"({_percent(direction_stats['load_agree_unsigned'], direction_stats['load_compared_unsigned']):.1f}%)"
            )
            print(
                "- sign agreement with load (signed15 decode): "
                f"{direction_stats['load_agree_signed15']}/{direction_stats['load_compared_signed15']} "
                f"({_percent(direction_stats['load_agree_signed15'], direction_stats['load_compared_signed15']):.1f}%)"
            )

    finally:
        if csv_file is not None:
            csv_file.close()

        if robot.is_connected:
            if cfg.disable_torque_on_exit:
                _disable_hold_torque(robot.bus)  # type: ignore[attr-defined]
            robot.disconnect()

    if (cfg.plot_current or (cfg.calculate_torque and cfg.plot_torque)) and plot_fig is not None:
        print("Sampling finished. The plot window will stay open until you close it.")
        plt.ioff()
        plt.show(block=True)


def main() -> None:
    replay_two_pose_current()  # type: ignore[call-arg]


if __name__ == "__main__":
    main()
