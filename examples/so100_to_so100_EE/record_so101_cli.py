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
CLI-based recording script for SO101 Leader → SO101 Follower with extended motor observation.

Records raw motor data (current, load) and computes derived quantities:
- Joint velocity from position delta
- Raw torque from current × gear ratio
- Signed current/torque based on load/velocity inference

Usage examples:
    # Basic usage with required arguments
    python record_so101_cli.py \\
      --follower-port /dev/ttyACM0 \\
      --leader-port /dev/ttyACM1 \\
      --repo-id DOBVLA/my_dataset

    # With optional parameters
    python record_so101_cli.py \\
      --follower-port /dev/ttyACM0 \\
      --leader-port /dev/ttyACM1 \\
      --repo-id DOBVLA/my_dataset \\
      --episodes 5 \\
      --fps 30 \\
      --task "Pick and place" \\
      --use-camera

    # Without camera
    python record_so101_cli.py \\
      --follower-port /dev/ttyACM0 \\
      --leader-port /dev/ttyACM1 \\
      --repo-id DOBVLA/my_dataset \\
      --no-camera
"""

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import rerun as rr

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.feature_utils import combine_feature_dicts
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import (
    aggregate_pipeline_dataset_features,
    create_initial_features,
)
from lerobot.processor import ActionProcessorStep, ObservationProcessorStep, RobotProcessorPipeline
from lerobot.processor.converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.robots.so_follower.observation_processors import (
    ComputeSignedCurrent,
    ComputeVelocity,
    ConvertCurrentToTorque,
)
from lerobot.robots.so_follower.dynamics.torque_estimator_processor import TorqueEstimatorProcessorStep
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import init_rerun

# Motor sensor constants
CURRENT_RAW_TO_MA = 6.5  # Feetech STS3215 conversion factor
TORQUE_CONSTANT_MNMS_PER_A = 31.8  # Feetech STS3215 torque constant

# SO101 follower arm gear ratios: 1/345 gearing on all six joints.
SO101_FOLLOWER_GEAR_RATIOS = {
    "shoulder_pan": 345,
    "shoulder_lift": 345,
    "elbow_flex": 345,
    "wrist_flex": 345,
    "wrist_roll": 345,
    "gripper": 345,
}


@dataclass
class LeaderJointTelemetryRerunLogger(ActionProcessorStep):
    """Display-only processor that logs leader joint position and velocity to rerun."""

    motor_names: list[str]
    log_every_steps: int = 10
    _step_idx: int = field(default=0, init=False, repr=False)
    _prev_pos: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _prev_time: float = field(default=0.0, init=False, repr=False)

    def transform_features(self, features):
        return features

    def action(self, action: RobotAction) -> RobotAction:
        self._step_idx += 1
        now = time.perf_counter()
        should_log = self._step_idx % max(self.log_every_steps, 1) == 0

        for motor in self.motor_names:
            pos_key = f"{motor}.pos"
            if pos_key not in action:
                continue

            pos = float(action[pos_key])
            prev_pos = self._prev_pos.get(motor)
            prev_time = self._prev_time

            if prev_pos is None or prev_time <= 0.0:
                vel = 0.0
            else:
                dt = max(now - prev_time, 1e-6)
                vel = (pos - prev_pos) / dt

            self._prev_pos[motor] = pos

            if should_log:
                rr.log(f"joint_telemetry/leader/{motor}/position", rr.Scalars(pos))
                rr.log(f"joint_telemetry/leader/{motor}/velocity", rr.Scalars(vel))

        self._prev_time = now
        return action


@dataclass
class FollowerJointTelemetryRerunLogger(ObservationProcessorStep):
    """Display-only processor that logs follower joint telemetry and signed torque channels."""

    motor_names: list[str]
    log_every_steps: int = 10
    _step_idx: int = field(default=0, init=False, repr=False)

    def transform_features(self, features):
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        self._step_idx += 1
        if self._step_idx % max(self.log_every_steps, 1) != 0:
            return obs

        for motor in self.motor_names:
            pos_key = f"{motor}.pos"
            vel_key = f"{motor}.vel"
            raw_key = f"{motor}.torque_raw_signed"
            calibrated_key = f"{motor}.torque_calibrated_signed"

            if pos_key in obs:
                rr.log(f"joint_telemetry/follower/{motor}/position", rr.Scalars(float(obs[pos_key])))

            if vel_key in obs:
                rr.log(f"joint_telemetry/follower/{motor}/velocity", rr.Scalars(float(obs[vel_key])))

            if raw_key in obs:
                rr.log(f"joint_telemetry/follower/{motor}/torque_proxy_signed_raw", rr.Scalars(float(obs[raw_key])))

            if calibrated_key in obs:
                rr.log(
                    f"joint_telemetry/follower/{motor}/torque_proxy_signed_calibrated",
                    rr.Scalars(float(obs[calibrated_key])),
                )

        return obs


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Record SO101 Leader → Follower teleoperation with extended motor observations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Required arguments
    parser.add_argument(
        "--follower-port",
        type=str,
        required=True,
        help="USB port for SO101 Follower arm (e.g., /dev/ttyACM0)",
    )
    parser.add_argument(
        "--leader-port",
        type=str,
        required=True,
        help="USB port for SO101 Leader arm (e.g., /dev/ttyACM1)",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="HuggingFace Hub repo ID (e.g., username/dataset-name)",
    )

    # Optional arguments
    parser.add_argument(
        "--episodes",
        type=int,
        default=2,
        help="Number of episodes to record (default: 2)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Recording FPS (default: 30)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Teleoperated task",
        help="Task description (default: 'Teleoperated task')",
    )
    parser.add_argument(
        "--camera",
        action="append",
        default=[],
        help=(
            "Camera specification. Provide multiple times for multiple cameras. "
            "Format: NAME:INDEX or INDEX. Examples: --camera top:0 --camera wrist:1 or --camera 0"
        ),
    )

    # Camera flags
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument(
        "--use-camera",
        action="store_true",
        help="Enable camera recording",
    )
    camera_group.add_argument(
        "--no-camera",
        action="store_true",
        help="Disable camera recording",
    )

    parser.add_argument(
        "--episode-time",
        type=int,
        default=60,
        help="Episode duration in seconds (default: 60)",
    )
    parser.add_argument(
        "--reset-time",
        type=int,
        default=10,
        help="Reset duration in seconds between episodes (default: 10)",
    )
    parser.add_argument(
        "--rerun-signed-torque-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If enabled, rerun viewer logs only focused joint telemetry: "
            "leader/follower position+velocity and follower signed torque proxies."
        ),
    )

    return parser.parse_args()


def validate_args(args):
    """Validate command-line arguments."""
    errors = []

    # Check ports
    if not args.follower_port.startswith("/dev/"):
        errors.append(f"Follower port must start with /dev/: {args.follower_port}")

    if not args.leader_port.startswith("/dev/"):
        errors.append(f"Leader port must start with /dev/: {args.leader_port}")

    # Check numeric parameters
    if args.episodes < 1:
        errors.append("Episodes must be >= 1")
    if args.fps < 1 or args.fps > 60:
        errors.append("FPS must be between 1 and 60")
    if args.episode_time < 1:
        errors.append("Episode time must be >= 1")
    if args.reset_time < 0:
        errors.append("Reset time must be >= 0")
    # Validate camera specs if provided. Specs are either NAME:INDEX or INDEX
    for spec in getattr(args, "camera", []) or []:
        # allow empty list (no cameras)
        if not spec:
            errors.append("Camera spec cannot be empty")
            continue
        if ":" in spec:
            _, idx = spec.split(":", 1)
        else:
            idx = spec
        try:
            ival = int(idx)
            if ival < 0:
                errors.append(f"Camera index must be >= 0: {spec}")
        except Exception:
            errors.append(f"Invalid camera spec (expect NAME:INDEX or INDEX): {spec}")

    if errors:
        print("❌ Argument validation failed:")
        for error in errors:
            print(f"  - {error}")
        return False

    return True


def main():
    args = parse_args()

    if not validate_args(args):
        return 1

    # Determine camera usage
    use_camera = args.use_camera if args.use_camera else not args.no_camera
    # Motor names and gear ratios
    motor_names = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
    gear_ratios = SO101_FOLLOWER_GEAR_RATIOS.copy()
    dataset_root = HF_LEROBOT_HOME / args.repo_id

    print("\n" + "=" * 70)
    print("SO101 Leader → Follower Recording with Torque")
    print("=" * 70)
    print(f"Dataset:        {args.repo_id}")
    print(f"Follower port:  {args.follower_port}")
    print(f"Leader port:    {args.leader_port}")
    print(f"Episodes:       {args.episodes}")
    print(f"FPS:            {args.fps}")
    print(f"Task:           {args.task}")
    if use_camera:
        cam_specs = args.camera if getattr(args, "camera", None) else []
        if cam_specs:
            cam_display = ", ".join(cam_specs)
        else:
            cam_display = "front:0"
        print(f"Camera:         Yes ({cam_display})")
    else:
        print("Camera:         No")
    print(f"Gear ratios:     {gear_ratios}")
    print(f"Dataset root:    {dataset_root}")
    print("=" * 70 + "\n")

    listener = None
    robot = None
    teleop = None
    dataset = None

    try:
        # Build cameras dict from CLI specs (supports multiple cameras)
        cameras = {}
        if use_camera:
            specs = args.camera if getattr(args, "camera", None) else ["front:0"]
            for i, spec in enumerate(specs):
                if ":" in spec:
                    name, idx = spec.split(":", 1)
                else:
                    name = f"camera{i}"
                    idx = spec
                try:
                    idx_i = int(idx)
                except Exception:
                    idx_i = idx
                cameras[name] = OpenCVCameraConfig(index_or_path=idx_i, width=640, height=480, fps=args.fps)

        # Create robot and teleoperator configurations
        robot_config = SO101FollowerConfig(
            port=args.follower_port,
            id="follower_arm",
            cameras=cameras,
            use_degrees=True,
        )
        teleop_config = SO101LeaderConfig(
            port=args.leader_port,
            id="leader_arm",
        )

        print("🤖 Initializing robots...")
        robot = SO101Follower(robot_config)
        teleop = SO101Leader(teleop_config)

        observation_feature_keys = set(robot.observation_features.keys())
        has_raw_current_load = all(
            (f"{motor}.current_raw" in observation_feature_keys)
            and (f"{motor}.load_raw" in observation_feature_keys)
            for motor in motor_names
        )

        # Identity pipelines are still required by record_loop for action flow.
        teleop_steps = []
        if args.rerun_signed_torque_only:
            teleop_steps.append(
                LeaderJointTelemetryRerunLogger(
                    motor_names=motor_names,
                    log_every_steps=max(args.fps // 3, 1),
                )
            )

        teleop_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
            steps=teleop_steps,
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
        robot_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
            steps=[],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

        # Build observation processor pipeline
        print("🔧 Building processor pipeline...")
        observation_steps = [ComputeVelocity(motor_names=motor_names)]
        if has_raw_current_load:
            observation_steps.extend(
                [
                    ConvertCurrentToTorque(
                        motor_names=motor_names,
                        current_raw_to_ma=CURRENT_RAW_TO_MA,
                        torque_constant_mNm_per_A=TORQUE_CONSTANT_MNMS_PER_A,
                        gear_ratios=gear_ratios,
                    ),
                    ComputeSignedCurrent(
                        motor_names=motor_names,
                        current_raw_to_ma=CURRENT_RAW_TO_MA,
                    ),
                    TorqueEstimatorProcessorStep(
                        motor_names=motor_names,
                        urdf_path="SOARM101/SO101/so101_new_calib.urdf",
                        robot_type="so101_follower",
                        emit_balance_terms=True,  # Record all 7 torque balance channels
                        estimate_acceleration=False,
                    ),
                ]
            )
            if args.rerun_signed_torque_only:
                observation_steps.append(
                    FollowerJointTelemetryRerunLogger(
                        motor_names=motor_names,
                        log_every_steps=max(args.fps // 3, 1),
                    )
                )
        else:
            print(
                "⚠️  Raw motor current/load features are not available on this follower config. "
                "Recording will continue without torque/current-derived features."
            )

        robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
            steps=observation_steps,
            to_transition=observation_to_transition,
            to_output=transition_to_observation,
        )

        # Create or resume dataset
        dataset_features = combine_feature_dicts(
            # Action features from leader
            aggregate_pipeline_dataset_features(
                pipeline=teleop_action_processor,
                initial_features=create_initial_features(action=teleop.action_features),
                use_videos=False,
            ),
            # Observation features
            aggregate_pipeline_dataset_features(
                pipeline=robot_observation_processor,
                initial_features=create_initial_features(observation=robot.observation_features),
                use_videos=use_camera,
            ),
        )
        dataset_exists = dataset_root.exists()
        if dataset_exists:
            print(f"📦 Resuming existing dataset at {dataset_root}...")
            try:
                dataset = LeRobotDataset.resume(
                    repo_id=args.repo_id,
                    root=dataset_root,
                )
            except Exception as resume_error:
                fallback_root = dataset_root.parent / f"{dataset_root.name}_recording_{time.strftime('%Y%m%d_%H%M%S')}"
                print(
                    "⚠️  Could not resume the existing dataset locally or from the Hub. "
                    f"Creating a new local dataset at {fallback_root} instead: {resume_error}"
                )
                dataset = LeRobotDataset.create(
                    repo_id=args.repo_id,
                    fps=args.fps,
                    features=dataset_features,
                    root=fallback_root,
                    robot_type=robot.name,
                    use_videos=use_camera,
                    image_writer_threads=4 if use_camera else 1,
                )
        else:
            print("📦 Creating dataset...")
            dataset = LeRobotDataset.create(
                repo_id=args.repo_id,
                fps=args.fps,
                features=dataset_features,
                robot_type=robot.name,
                use_videos=use_camera,
                image_writer_threads=4 if use_camera else 1,
            )

        # Connect robots
        print("🔌 Connecting robots...")
        robot.connect()
        teleop.connect()

        if not robot.is_connected or not teleop.is_connected:
            raise ValueError("Robot or teleop connection failed!")

        # Initialize UI
        listener, events = init_keyboard_listener()
        init_rerun(session_name="so101_record_cli")

        print("\n" + "=" * 70)
        print("✅ Ready to record!")
        print("=" * 70)
        print("Recording will include:")
        print("  - Leader arm joint commands")
        print("  - Follower arm joint positions")
        print("  - Computed joint velocities")
        if has_raw_current_load:
            print("  - Raw motor current and load")
            print("  - Raw torque estimates")
            print("  - Signed current and torque")
        if use_camera:
            print("  - Camera videos")
        print("=" * 70 + "\n")

        # Record episodes
        episode_idx = 0
        # Keep default Rerun stream enabled when camera is active so images are visible,
        # while still allowing focused telemetry loggers in signed-torque-only mode.
        display_data = use_camera or not args.rerun_signed_torque_only
        while episode_idx < args.episodes and not events["stop_recording"]:
            log_say(f"Recording episode {episode_idx + 1} of {args.episodes}")

            # Main record loop
            record_loop(
                robot=robot,
                events=events,
                fps=args.fps,
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                robot_observation_processor=robot_observation_processor,
                teleop=teleop,
                dataset=dataset,
                control_time_s=args.episode_time,
                single_task=args.task,
                display_data=display_data,
            )

            # Reset if not stopping
            if not events["stop_recording"] and (
                episode_idx < args.episodes - 1 or events["rerecord_episode"]
            ):
                log_say("Resetting environment...")
                record_loop(
                    robot=robot,
                    events=events,
                    fps=args.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    teleop=teleop,
                    control_time_s=args.reset_time,
                    single_task=args.task,
                    display_data=display_data,
                )

            if events["rerecord_episode"]:
                log_say("Re-recording episode")
                events["rerecord_episode"] = False
                events["exit_early"] = False
                dataset.clear_episode_buffer()
                continue

            # Save episode
            dataset.save_episode()
            episode_idx += 1

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return 1

    finally:
        # Cleanup
        log_say("Stopping...")
        try:
            if robot is not None:
                robot.disconnect()
            if teleop is not None:
                teleop.disconnect()
            if listener is not None:
                listener.stop()
            if dataset is not None:
                dataset.finalize()
                dataset.push_to_hub()
        except:
            pass

    print("\n✅ Recording complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
