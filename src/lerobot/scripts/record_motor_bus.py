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
Record raw motor bus signals while teleoperating a robot, for offline filter/estimator analysis.

Drives the follower arm via a teleoperator and records the raw motor observations
(position, hardware velocity, raw current, raw load) at a configurable rate.
A JSON sidecar captures robot type, motor names, and sampling parameters so the
data is self-describing.

The CSV can be replayed offline with a replay script to test filter tuning or the
torque-estimator pipeline without reconnecting hardware.

Example usage:

    lerobot-record-motor-bus \\
        --robot.type=so101_follower \\
        --robot.port=/dev/tty.usbmodem58760431541 \\
        --robot.id=black \\
        --teleop.type=so101_leader \\
        --teleop.port=/dev/tty.usbmodem58760431551 \\
        --teleop.id=blue \\
        --duration_s=30 \\
        --sample_hz=100

    # Custom output directory and session label:
    lerobot-record-motor-bus \\
        --robot.type=so101_follower \\
        --robot.port=/dev/tty.usbmodem58760431541 \\
        --teleop.type=so101_leader \\
        --teleop.port=/dev/tty.usbmodem58760431551 \\
        --duration_s=60 \\
        --sample_hz=50 \\
        --output_dir=motor_recordings \\
        --session_name=wrist_flex_sweep
"""

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from pprint import pformat

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.processor import (
    RobotAction,
    RobotObservation,
    RobotProcessorPipeline,
    make_default_processors,
)
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    so_follower,
    unitree_g1 as unitree_g1_robot,
)
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_rebot_102_leader,
    bi_so_leader,
    gamepad,
    homunculus,
    keyboard,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    openarm_mini,
    reachy2_teleoperator,
    rebot_102_leader,
    so_leader,
    unitree_g1,
)
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging
from lerobot.utils.visualization_utils import (
    init_rerun,
    log_motor_signals_to_rerun,
    send_so_arm_blueprint,
    shutdown_rerun,
)

logger = logging.getLogger(__name__)

# Motor signal suffixes read from get_observation().
_MOTOR_OBS_SUFFIXES = (".pos", ".vel_hw", ".current_raw", ".load_raw")


@dataclass
class RecordMotorBusConfig:
    robot: RobotConfig
    teleop: TeleoperatorConfig
    # Duration of the recording. Ctrl+C stops early.
    duration_s: float = 60.0
    # Motor bus polling rate (Hz). Hardware USB serial achieves ~100 Hz for 6-joint arms.
    sample_hz: float = 100.0
    # Directory where CSV and JSON sidecar are written.
    output_dir: str = "motor_recordings"
    # Filename stem (no extension). Auto-generated from UTC timestamp when None.
    session_name: str | None = None


def _motor_fieldnames(motor_names: list[str]) -> list[str]:
    return ["elapsed_s", "timestamp_s"] + [
        f"{m}{s}" for m in motor_names for s in _MOTOR_OBS_SUFFIXES
    ]


def _record_loop(
    teleop: Teleoperator,
    robot: Robot,
    teleop_action_processor: RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    robot_action_processor: RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    motor_names: list[str],
    obs_keys: set[str],
    fieldnames: list[str],
    writer: csv.DictWriter,
    duration_s: float,
    sample_hz: float,
) -> int:
    period = 1.0 / sample_hz
    start = time.perf_counter()
    n = 0
    elapsed = 0.0

    import rerun as rr

    logger.info(
        "Recording %.1f s at %.0f Hz — teleoperate the arm now. Ctrl+C to stop early.",
        duration_s,
        sample_hz,
    )
    try:
        while True:
            loop_start = time.perf_counter()
            elapsed = loop_start - start
            if elapsed >= duration_s:
                break

            obs = robot.get_observation()

            rr.set_time_seconds("elapsed_s", elapsed)
            log_motor_signals_to_rerun(obs, motor_names)

            raw_action = teleop.get_action()
            teleop_action = teleop_action_processor((raw_action, obs))
            robot_action = robot_action_processor((teleop_action, obs))
            robot.send_action(robot_action)

            row: dict = {"elapsed_s": elapsed, "timestamp_s": time.time()}
            for key in obs_keys:
                val = obs.get(key)
                if val is not None:
                    row[key] = float(val)
            writer.writerow(row)
            n += 1

            busy = time.perf_counter() - loop_start
            precise_sleep(max(period - busy, 0.0))

    except KeyboardInterrupt:
        logger.info("Recording stopped early at %.1f s (%d samples).", elapsed, n)

    return n


@parser.wrap()
def record_motor_bus(cfg: RecordMotorBusConfig):
    init_logging()
    logger.info(pformat(asdict(cfg)))

    teleop = make_teleoperator_from_config(cfg.teleop)
    robot = make_robot_from_config(cfg.robot)
    teleop_action_processor, robot_action_processor, _ = make_default_processors()
    _fresh_rerun = init_rerun(session_name="record_motor_bus")

    try:
        teleop.connect()
        robot.connect()

        motor_names = list(robot.bus.motors)
        obs_keys = {f"{m}{s}" for m in motor_names for s in _MOTOR_OBS_SUFFIXES}
        fieldnames = _motor_fieldnames(motor_names)

        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = cfg.session_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        csv_path = out_dir / f"{stem}.csv"
        meta_path = out_dir / f"{stem}_meta.json"

        meta = {
            "robot_type": cfg.robot.type,
            "robot_id": getattr(robot, "id", None),
            "motor_names": motor_names,
            "sample_hz": cfg.sample_hz,
            "duration_s": cfg.duration_s,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "fields": fieldnames,
        }
        logger.info("Writing to %s", csv_path)
        if _fresh_rerun:
            send_so_arm_blueprint(motor_names=motor_names)

        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            n = _record_loop(
                teleop=teleop,
                robot=robot,
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                motor_names=motor_names,
                obs_keys=obs_keys,
                fieldnames=fieldnames,
                writer=writer,
                duration_s=cfg.duration_s,
                sample_hz=cfg.sample_hz,
            )

        meta["n_samples"] = n
        meta["actual_hz"] = round(n / max(cfg.duration_s, 1e-3), 1)
        meta_path.write_text(json.dumps(meta, indent=2))

        logger.info("Saved %d samples → %s", n, csv_path)
        logger.info("Metadata          → %s", meta_path)

    finally:
        teleop.disconnect()
        robot.disconnect()
        shutdown_rerun()


def main():
    register_third_party_plugins()
    record_motor_bus()


if __name__ == "__main__":
    main()
