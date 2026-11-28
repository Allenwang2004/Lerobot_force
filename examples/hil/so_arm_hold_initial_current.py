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
Hold a SO leader arm at its initial pose and stream per-servo electrical current in mA.

This script captures the current pose immediately after connection, then continuously
re-sends that same pose so the arm keeps its initial state while you manually apply
external forces to test load.

Example:
    python examples/hil/so_arm_hold_initial_current.py \
      --teleop.type=so101_leader \
      --teleop.port=/dev/ttyACM0 \
      --teleop.id=follower_yellow_1
"""

import csv
import json
import signal
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

from lerobot.configs import parser
from lerobot.teleoperators import (  # noqa: F401
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_so_leader,
    gamepad,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    openarm_mini,
    so_leader,
)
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
class HoldInitialCurrentConfig:
    teleop: TeleoperatorConfig

    # Hold command send rate (Hz)
    hold_fps: int = 50
    # Current sampling rate (Hz)
    current_fps: int = 30
    # Optional duration. If None, run until Ctrl+C.
    duration_s: float | None = None
    # Feetech STS3215 conversion factor from raw register units to mA.
    # If your hardware/firmware differs, override from CLI.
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
    # CSV output path. If omitted from CLI, a timestamped file is created in the current directory.
    csv_path: Path | None = None
    # Print extra sanity telemetry (Present_Load + position delta from initial pose).
    sanity_print: bool = True
    # Show a live current graph.
    plot_current: bool = True
    # Time window shown in the graph, in seconds.
    plot_window_s: float = 30.0
    # Disable torque before disconnect.
    disable_torque_on_exit: bool = True
    # Keep False to avoid calibration prompts during this test utility.
    calibrate_on_connect: bool = False


@parser.wrap()
def hold_initial_current(cfg: HoldInitialCurrentConfig) -> None:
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
        return candidates[-1]

    def _load_calibration(motor_names: list[str]) -> dict[str, dict[str, float]] | None:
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
        calibration: dict[str, dict[str, float]] = {}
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
        coeffs: dict[str, float],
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

    def _infer_sign(load_raw: float | None, velocity: float) -> int:
        if load_raw is not None:
            if load_raw > 0:
                return 1
            if load_raw < 0:
                return -1
        if velocity > 0:
            return 1
        if velocity < 0:
            return -1
        return 0

    teleop = make_teleoperator_from_config(cfg.teleop)

    if not hasattr(teleop, "bus"):
        raise TypeError("Selected teleoperator does not expose a motor bus.")

    teleop.connect(calibrate=cfg.calibrate_on_connect)

    csv_file = None
    csv_writer = None
    plot_fig = None
    plot_ax = None
    plot_lines = {}
    plot_times = deque()
    plot_currents = {}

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

    try:
        bus = teleop.bus  # type: ignore[attr-defined]

        # Read initial pose first to avoid intentional movement.
        initial_pose = bus.sync_read("Present_Position")

        # Enable holding torque, then command the exact captured pose.
        _enable_hold_torque(bus)
        bus.sync_write("Goal_Position", initial_pose)

        motor_names = list(bus.motors)
        calibration = _load_calibration(motor_names)

        # Initialize gear ratios if not provided
        # Auto-detect gear ratios based on teleop type if not provided
        if cfg.gear_ratios is None:
            teleop_type = getattr(cfg.teleop, "type", "").lower()
            if "leader" in teleop_type:
                cfg.gear_ratios = SO101_LEADER_GEAR_RATIOS.copy()
                print(f"Auto-loaded SO101 leader gear ratios")
            elif "follower" in teleop_type:
                cfg.gear_ratios = SO101_FOLLOWER_GEAR_RATIOS.copy()
                print(f"Auto-loaded SO101 follower gear ratios")
            else:
                cfg.gear_ratios = SO101_FOLLOWER_GEAR_RATIOS.copy()
                print(f"Teleop type '{teleop_type}' not recognized, using SO101 follower defaults (all 345:1)")
        
        # Helper function to get gear ratio for a motor (with fallback)
        def _get_gear_ratio(motor_name: str) -> float:
            if motor_name in cfg.gear_ratios:
                return cfg.gear_ratios[motor_name]
            # Fallback: use a sensible default based on motor position
            print(f"Warning: no gear ratio found for {motor_name}, using default 345")
            return 345.0

        csv_path = cfg.csv_path
        if csv_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            csv_path = Path(f"so_arm_hold_initial_current_{timestamp}.csv")

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="")
        fieldnames = ["time_s"]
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
            fieldnames += [f"{name}_delta_pos" for name in motor_names]
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

        print("Connected.")
        print("Captured initial pose and holding that exact pose.")
        print("Reading Present_Current and converting to mA.")
        print(f"Writing CSV to: {csv_path.resolve()}")
        if cfg.sanity_print:
            print("Sanity telemetry enabled: Present_Load + delta position from initial pose.")
        if cfg.calculate_torque and cfg.use_calibrated_torque_proxy:
            if calibration is None:
                print("Calibrated torque proxy requested but no calibration loaded. Using raw torque only.")
            else:
                print("Calibrated torque proxy enabled.")
        if cfg.plot_current:
            print("Live plot enabled: current in mA per servo.")
        print("Press Ctrl+C to stop.\n")

        if cfg.plot_current:
            plt.ion()
            plot_fig, plot_ax = plt.subplots(figsize=(10, 6))
            plot_ax.set_title("Servo current in real time")
            plot_ax.set_xlabel("Time (s)")
            plot_ax.set_ylabel("Current (mA)")
            plot_ax.grid(True, alpha=0.3)
            for name in motor_names:
                plot_currents[name] = deque()
                (line,) = plot_ax.plot([], [], label=name, linewidth=2)
                plot_lines[name] = line
            plot_ax.legend(loc="upper right")
            plt.show(block=False)

        hold_period = 1.0 / cfg.hold_fps
        sample_period = 1.0 / cfg.current_fps

        start_t = time.perf_counter()
        next_hold_t = start_t
        next_sample_t = start_t
        prev_pos = initial_pose.copy()
        prev_t = start_t

        while not should_stop:
            now = time.perf_counter()

            if cfg.duration_s is not None and (now - start_t) >= cfg.duration_s:
                break

            if now >= next_hold_t:
                bus.sync_write("Goal_Position", initial_pose)
                next_hold_t += hold_period

            if now >= next_sample_t:
                currents_raw = bus.sync_read("Present_Current", normalize=False)
                currents_ma = {
                    name: float(currents_raw[name]) * cfg.current_raw_to_ma
                    for name in motor_names
                }
                loads_raw = bus.sync_read("Present_Load", normalize=False)
                
                torques_mNm = {}
                if cfg.calculate_torque:
                    torques_mNm = {
                        name: (currents_ma[name] / 1000.0) * cfg.torque_constant_mNm_per_A * _get_gear_ratio(name)
                        for name in motor_names
                    }

                present_pos = bus.sync_read("Present_Position")
                dt = max(now - prev_t, 1e-6)
                velocities = {
                    name: (float(present_pos[name]) - float(prev_pos[name])) / dt
                    for name in motor_names
                }

                cal_current_raw = {}
                cal_torque_mNm = {}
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
                            (signed_current_ma[name] / 1000.0)
                            * cfg.torque_constant_mNm_per_A
                            * _get_gear_ratio(name)
                        )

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
                delta_pos = {}
                if cfg.sanity_print:
                    present_pos = bus.sync_read("Present_Position")
                    delta_pos = {
                        name: float(present_pos[name]) - float(initial_pose[name])
                        for name in motor_names
                    }

                elapsed_s = now - start_t
                msg = " | ".join(
                    f"{name}: {currents_ma[name]:8.2f} mA (raw={int(currents_raw[name]):5d})"
                    for name in motor_names
                )
                if cfg.calculate_torque:
                    torque_msg = " | ".join(
                        f"{name}: {torques_mNm[name]:8.2f} mNm"
                        for name in motor_names
                    )
                    msg = f"{msg} || torque: {torque_msg}"
                    signed_torque_msg = " | ".join(
                        f"{name}: {signed_torque_mNm[name]:8.2f} mNm"
                        for name in motor_names
                    )
                    msg = f"{msg} || signed_torque: {signed_torque_msg}"
                    if cfg.use_calibrated_torque_proxy and cal_torque_mNm:
                        cal_msg = " | ".join(
                            f"{name}: {cal_torque_mNm.get(name, torques_mNm[name]):8.2f} mNm"
                            for name in motor_names
                        )
                        msg = f"{msg} || cal_torque: {cal_msg}"
                        signed_cal_msg = " | ".join(
                            f"{name}: {signed_cal_torque_mNm.get(name, signed_torque_mNm[name]):8.2f} mNm"
                            for name in motor_names
                        )
                        msg = f"{msg} || signed_cal_torque: {signed_cal_msg}"
                if cfg.sanity_print:
                    sanity_msg = " | ".join(
                        f"{name}: load={int(loads_raw[name]):5d}, dpos={delta_pos[name]:8.3f}"
                        for name in motor_names
                    )
                    msg = f"{msg} || {sanity_msg}"
                print(f"t={elapsed_s:7.3f}s | {msg}")

                row = {"time_s": elapsed_s}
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
                        row[f"{name}_delta_pos"] = delta_pos[name]
                csv_writer.writerow(row)

                prev_pos = present_pos
                prev_t = now

                if cfg.plot_current:
                    plot_times.append(elapsed_s)
                    for name in motor_names:
                        plot_currents[name].append(currents_ma[name])

                    while plot_times and (plot_times[-1] - plot_times[0]) > cfg.plot_window_s:
                        plot_times.popleft()
                        for name in motor_names:
                            plot_currents[name].popleft()

                    if plot_times:
                        times = list(plot_times)
                        for name in motor_names:
                            plot_lines[name].set_data(times, list(plot_currents[name]))

                        xmin = max(0.0, times[-1] - cfg.plot_window_s)
                        xmax = max(cfg.plot_window_s, times[-1])
                        plot_ax.set_xlim(xmin, xmax)

                        all_values = [value for series in plot_currents.values() for value in series]
                        if all_values:
                            ymin = min(all_values)
                            ymax = max(all_values)
                            span = max(1.0, ymax - ymin)
                            plot_ax.set_ylim(ymin - 0.1 * span, ymax + 0.1 * span)

                        plot_fig.canvas.draw_idle()
                        plt.pause(0.001)

                next_sample_t += sample_period

            next_event_t = min(next_hold_t, next_sample_t)
            precise_sleep(max(next_event_t - time.perf_counter(), 0.0))

    finally:
        if csv_file is not None:
            csv_file.close()

        if teleop.is_connected:
            if cfg.disable_torque_on_exit:
                _disable_hold_torque(teleop.bus)  # type: ignore[attr-defined]
            teleop.disconnect()

    if cfg.plot_current and plot_fig is not None:
        print("Sampling finished. The plot window will stay open until you close it.")
        plt.ioff()
        plt.show(block=True)


def main() -> None:
    hold_initial_current()


if __name__ == "__main__":
    main()
