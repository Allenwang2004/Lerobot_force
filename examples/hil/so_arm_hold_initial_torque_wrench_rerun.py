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
Hold a SO arm at its initial pose and visualize estimated joint torques and
end-effector wrench in Rerun.

This script captures the current pose immediately after connection, then keeps
re-sending that same pose while it computes torque estimates from the live
motor telemetry. The estimated torques and end-effector wrench components are
streamed to Rerun as time series.

If the end-effector Jacobian is rank-deficient or ill-conditioned for the
current pose, the wrench channels are logged as NaN.

Example:
    python examples/hil/so_arm_hold_initial_torque_wrench_rerun.py \
      --teleop.type=so101_follower \
      --teleop.port=/dev/ttyACM0 \
      --teleop.id=follower_yellow_1
"""

import signal
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr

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
from lerobot.robots.so_follower.dynamics import TorqueEstimatorProcessorStep
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun


@dataclass
class HoldTorqueWrenchRerunConfig:
    teleop: TeleoperatorConfig

    hold_fps: int = 50
    current_fps: int = 30
    duration_s: float | None = None
    calibration_path: Path | None = None
    use_symbolic: bool = False
    emit_balance_terms: bool = True
    estimate_acceleration: bool = False
    wrench_condition_threshold: float = 1e6
    reduced_wrench_mode: bool = True
    rerun_session_name: str = "so101_hold_torque_wrench"
    disable_torque_on_exit: bool = True
    calibrate_on_connect: bool = False


def _build_observation_from_bus(bus, motor_names: list[str]) -> dict[str, float]:
    position = bus.sync_read("Present_Position")
    velocity = bus.sync_read("Present_Velocity")
    current_raw = bus.sync_read("Present_Current", normalize=False)
    load_raw = bus.sync_read("Present_Load", normalize=False)

    obs: dict[str, float] = {}
    for motor in motor_names:
        obs[f"{motor}.pos"] = float(position[motor])
        obs[f"{motor}.vel"] = float(velocity.get(motor, 0.0))
        obs[f"{motor}.current_raw"] = float(current_raw.get(motor, 0.0))
        obs[f"{motor}.load_raw"] = float(load_raw.get(motor, 0.0))

    return obs


def _log_estimates_to_rerun(obs: dict[str, float], motor_names: list[str], elapsed_s: float) -> None:
    rr.set_time("time_s", duration=elapsed_s)

    for motor in motor_names:
        torque_key = f"{motor}.torque_estimated"
        if torque_key in obs:
            rr.log(
                f"torque_estimation/joints/{motor}/estimated_Nm",
                rr.Scalars(float(obs[torque_key])),
            )

        component_keys = [
            ("motor_signed", "torque_motor_signed"),
            ("gravity", "torque_gravity"),
            ("viscous", "torque_viscous"),
            ("coriolis", "torque_coriolis"),
            ("inertial", "torque_inertial"),
            ("model", "torque_model"),
            ("balance_error", "torque_balance_error"),
        ]
        for component_name, obs_key_suffix in component_keys:
            obs_key = f"{motor}.{obs_key_suffix}"
            if obs_key in obs:
                rr.log(
                    f"torque_estimation/joints/{motor}/components/{component_name}_Nm",
                    rr.Scalars(float(obs[obs_key])),
                )

    wrench_keys = [
        ("force_x", "N"),
        ("force_y", "N"),
        ("force_z", "N"),
        ("moment_x", "Nm"),
        ("moment_y", "Nm"),
        ("moment_z", "Nm"),
    ]
    for wrench_key, unit in wrench_keys:
        key = f"end_effector.{wrench_key}"
        if key in obs:
            rr.log(
                f"torque_estimation/end_effector/{wrench_key}_{unit}",
                rr.Scalars(float(obs[key])),
            )

    if "end_effector.force_x" in obs:
        wrench_is_valid = float(np.isfinite(obs["end_effector.force_x"]))
        rr.log("torque_estimation/end_effector/wrench_valid", rr.Scalars(wrench_is_valid))


@parser.wrap()
def hold_initial_torque_wrench_rerun(cfg: HoldTorqueWrenchRerunConfig) -> None:
    should_stop = False

    def _request_stop(_signum, _frame):
        nonlocal should_stop
        should_stop = True

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    teleop = make_teleoperator_from_config(cfg.teleop)

    if not hasattr(teleop, "bus"):
        raise TypeError("Selected teleoperator does not expose a motor bus.")

    teleop.connect(calibrate=cfg.calibrate_on_connect)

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
        motor_names = list(bus.motors)

        initial_pose = bus.sync_read("Present_Position")
        _enable_hold_torque(bus)
        bus.sync_write("Goal_Position", initial_pose)

        processor = TorqueEstimatorProcessorStep(
            motor_names=motor_names,
            urdf_path="SOARM101/SO101/so101_new_calib.urdf",
            robot_type="so101_follower",
            calibration_path=str(cfg.calibration_path) if cfg.calibration_path else None,
            estimate_acceleration=cfg.estimate_acceleration,
            emit_balance_terms=True,
            use_symbolic=cfg.use_symbolic,
            wrench_condition_threshold=cfg.wrench_condition_threshold,
            reduced_wrench_mode=cfg.reduced_wrench_mode,
        )

        init_rerun(session_name=cfg.rerun_session_name)

        print("Connected.")
        print("Captured initial pose and holding that exact pose.")
        print("Streaming estimated torques and end-effector wrench to Rerun.")
        if cfg.reduced_wrench_mode:
            print("Reduced-wrench mode enabled: the gripper DOF is ignored to produce a least-squares wrench.")
        else:
            print("If the wrench is not observable at the current pose, the channels will be NaN.")
        print("Press Ctrl+C to stop.\n")

        hold_period = 1.0 / cfg.hold_fps
        sample_period = 1.0 / cfg.current_fps

        start_t = time.perf_counter()
        next_hold_t = start_t
        next_sample_t = start_t

        while not should_stop:
            now = time.perf_counter()

            if cfg.duration_s is not None and (now - start_t) >= cfg.duration_s:
                break

            if now >= next_hold_t:
                bus.sync_write("Goal_Position", initial_pose)
                next_hold_t += hold_period

            if now >= next_sample_t:
                raw_obs = _build_observation_from_bus(bus, motor_names)
                processed_obs = processor.observation(raw_obs)
                elapsed_s = now - start_t

                _log_estimates_to_rerun(processed_obs, motor_names, elapsed_s)

                torque_values = [processed_obs.get(f"{motor}.torque_estimated") for motor in motor_names]
                wrench_values = [
                    processed_obs.get("end_effector.force_x"),
                    processed_obs.get("end_effector.force_y"),
                    processed_obs.get("end_effector.force_z"),
                    processed_obs.get("end_effector.moment_x"),
                    processed_obs.get("end_effector.moment_y"),
                    processed_obs.get("end_effector.moment_z"),
                ]

                torque_text = ", ".join(
                    f"{motor}={value:.2f}" if value is not None and np.isfinite(value) else f"{motor}=nan"
                    for motor, value in zip(motor_names, torque_values, strict=False)
                )
                wrench_text = ", ".join(
                    f"{label}={value:.2f}" if value is not None and np.isfinite(value) else f"{label}=nan"
                    for label, value in zip(
                        ["Fx", "Fy", "Fz", "Mx", "My", "Mz"],
                        wrench_values,
                        strict=False,
                    )
                )
                print(f"t={elapsed_s:7.3f}s | torques: {torque_text} | wrench: {wrench_text}")

                next_sample_t += sample_period

            next_event_t = min(next_hold_t, next_sample_t)
            precise_sleep(max(next_event_t - time.perf_counter(), 0.0))

    finally:
        if teleop.is_connected:
            if cfg.disable_torque_on_exit:
                _disable_hold_torque(teleop.bus)  # type: ignore[attr-defined]
            teleop.disconnect()


def main() -> None:
    hold_initial_torque_wrench_rerun()


if __name__ == "__main__":
    main()