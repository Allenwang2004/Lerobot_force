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

"""Entry point for SO follower dynamic friction calibration."""

import logging
from dataclasses import dataclass
from pprint import pformat

import draccus  # type: ignore[import-not-found]

from lerobot.robots import (  # noqa: F401
    RobotConfig,
    make_robot_from_config,
    so_follower,
)
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging

from lerobot.robots.so_follower.dynamics.calibration import SOFrictionCalibrationConfig, run_dynamic_calibration

logger = logging.getLogger(__name__)


@dataclass
class CalibrateSODynamicsConfig:
    robot: RobotConfig
    sweep_speeds_deg_s: list[float] | None = None
    control_hz: int = 30
    sample_hz: int = 30
    midpoint_move_s: float = 2.5
    settle_s: float = 1.75
    max_sweep_span_deg: float = 30.0
    min_sweep_span_deg: float = 15.0
    max_segment_s: float = 12.0
    model_selection: str = "stribeck"
    auto_select_r2_margin: float = 0.02
    wrist_roll_and_gripper_weight: float = 2.0
    output_dir: str | None = None
    save_raw_csv: bool = True
    visualize: bool = False

    def __post_init__(self):
        if self.sweep_speeds_deg_s is None:
            self.sweep_speeds_deg_s = [5.0, 10.0, 20.0, 30.0, 40.0]


@draccus.wrap()
def calibrate_so_dynamics(cfg: CalibrateSODynamicsConfig) -> None:
    init_logging()
    logger.info(pformat(cfg.__dict__))

    calibration_cfg = SOFrictionCalibrationConfig(
        robot=cfg.robot,
        sweep_speeds_deg_s=cfg.sweep_speeds_deg_s or [],
        control_hz=cfg.control_hz,
        sample_hz=cfg.sample_hz,
        midpoint_move_s=cfg.midpoint_move_s,
        settle_s=cfg.settle_s,
        max_sweep_span_deg=cfg.max_sweep_span_deg,
        min_sweep_span_deg=cfg.min_sweep_span_deg,
        max_segment_s=cfg.max_segment_s,
        model_selection=cfg.model_selection,
        auto_select_r2_margin=cfg.auto_select_r2_margin,
        wrist_roll_and_gripper_weight=cfg.wrist_roll_and_gripper_weight,
        output_dir=cfg.output_dir,
        save_raw_csv=cfg.save_raw_csv,
        visualize=cfg.visualize,
    )
    logger.info("Starting SO dynamic friction calibration for robot.id=%s", cfg.robot.id)
    calibration_path = run_dynamic_calibration(calibration_cfg)
    logger.info("Calibration written to %s", calibration_path)


def main():
    register_third_party_plugins()
    calibrate_so_dynamics()


if __name__ == "__main__":
    main()