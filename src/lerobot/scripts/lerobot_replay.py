# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
Replays the actions of an episode from a dataset on a robot.

Requires: pip install 'lerobot[core_scripts]'  (includes dataset + hardware + viz extras)

Examples:

```shell
lerobot-replay \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.id=black \
    --dataset.repo_id=<USER>/record-test \
    --dataset.episode=0
```

Example replay with bimanual so100:
```shell
lerobot-replay \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/tty.usbmodem5A460851411 \
  --robot.right_arm_config.port=/dev/tty.usbmodem5A460812391 \
  --robot.id=bimanual_follower \
  --dataset.repo_id=${HF_USER}/bimanual-so100-handover-cube \
  --dataset.episode=0
```

Example replay-and-save (record fresh sensor data while executing an existing episode):
```shell
lerobot-replay \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_arm \
    --robot.cameras.top.type=opencv \
    --robot.cameras.top.index_or_path=/dev/video2 \
    --robot.cameras.top.fps=30 \
    --robot.cameras.top.width=640 \
    --robot.cameras.top.height=480 \
    --robot.cameras.top.fourcc=MJPG \
    --dataset.repo_id=${HF_USER}/light_box_experiment \
    --dataset.episode=0 \
    --save_replay_data=true \
    --save_repo_id=${HF_USER}/light_box_experiment_replay \
    --save_task="light box pick and place" \
    --display_data=true
```

"""

import logging
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from pprint import pformat

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
)
from lerobot.processor import (
    make_default_processors,
    make_default_robot_action_processor,
)
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    bi_yam_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    lekiwi,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    sim_robot,
    so_follower,
    unitree_g1,
    yam_follower,
)
from lerobot.robots.so_follower.dynamics.torque_estimator_processor import (
    get_so_motor_names,
    make_so_torque_pipeline_steps,
)
from lerobot.robots.utils import check_control_rate, episode_ended
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.rerun_visualization import log_motor_signals_to_rerun, send_so_arm_blueprint
from lerobot.utils.utils import (
    init_logging,
    log_say,
)
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)


@dataclass
class DatasetReplayConfig:
    # Dataset identifier. By convention it should match '{hf_username}/{dataset_name}' (e.g. `lerobot/test`).
    repo_id: str
    # Episode to replay.
    episode: int
    # Root directory where the dataset will be stored (e.g. 'dataset/path'). If None, defaults to $HF_LEROBOT_HOME/repo_id.
    root: str | Path | None = None
    # Limit the frames per second. By default, uses the policy fps.
    fps: int = 30


@dataclass
class ReplayConfig:
    robot: RobotConfig
    dataset: DatasetReplayConfig
    # Use vocal synthesis to read events.
    play_sounds: bool = True
    # Display live observations during replay.
    display_data: bool = False
    # Visualization backend used when display_data is True: "rerun" or "foxglove".
    display_mode: str = "rerun"
    # Display data on a remote Rerun server.
    display_ip: str | None = None
    # Port of the remote Rerun server.
    display_port: int | None = None
    # Whether to display compressed images.
    display_compressed_images: bool = False
    # Enable physics-informed torque estimation during replay.
    enable_torque_estimator: bool = True
    # "ekf" (default) — auto-falls back to "lpf" (numerical) when CasADi is missing.
    estimation_method: str = "ekf"
    # Save fresh robot observations to a new dataset while replaying.
    # Useful for comparison experiments (e.g. no_box vs light_box vs heavy_box):
    # record one trajectory, then replay it multiple times with different payloads,
    # saving each replay as its own dataset. EKF torque/wrench signals are included
    # when enable_torque_estimator=True (the default).
    save_replay_data: bool = False
    # Resume writing into an existing replay dataset instead of creating a new one.
    resume: bool = False
    # Repo-id for the new dataset to create (required when save_replay_data=True).
    save_repo_id: str | None = None
    # Local root directory for the new dataset. Defaults to HF_LEROBOT_HOME/save_repo_id.
    save_root: str | Path | None = None
    # Task label written into each frame of the saved dataset.
    save_task: str = "replay"


@parser.wrap()
def replay(cfg: ReplayConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))

    if cfg.save_replay_data and not cfg.save_repo_id:
        raise ValueError("--save_repo_id is required when --save_replay_data=true")

    if cfg.display_data:
        init_visualization(cfg.display_mode, session_name="replay", ip=cfg.display_ip, port=cfg.display_port)
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    robot_action_processor = make_default_robot_action_processor()
    _, _, robot_observation_processor = make_default_processors()

    robot = make_robot_from_config(cfg.robot)
    dataset = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root, episodes=[cfg.dataset.episode])

    actions = dataset.select_columns(ACTION)
    check_control_rate(robot, dataset.fps)

    active_motor_names: list[str] = []
    if cfg.enable_torque_estimator:
        motor_names = get_so_motor_names(robot)
        if motor_names:
            robot_observation_processor.steps = list(robot_observation_processor.steps) + make_so_torque_pipeline_steps(
                motor_names,
                cfg.robot.type,
                robot.id,
                estimation_method=cfg.estimation_method,
            )
            active_motor_names = motor_names
            logging.info("Torque estimator pipeline enabled for %s", ", ".join(motor_names))
        else:
            logging.warning("enable_torque_estimator=true but required SO motor features not found")

    # Build and create the save dataset before connecting the robot.
    save_dataset = None
    if cfg.save_replay_data:
        action_features = aggregate_pipeline_dataset_features(
            pipeline=robot_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=True,
        )
        obs_features = aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        )
        dataset_features = combine_feature_dicts(action_features, obs_features)
        num_cameras = len(getattr(robot, "cameras", {}))
        if cfg.resume:
            if cfg.save_root is None:
                raise ValueError("--resume=true requires --save_root=... so replay can reopen the existing dataset")
            save_dataset = LeRobotDataset.resume(
                cfg.save_repo_id,
                root=cfg.save_root,
                batch_encoding_size=1,
                image_writer_processes=0,
                image_writer_threads=num_cameras,
            )
        else:
            save_dataset = LeRobotDataset.create(
                cfg.save_repo_id,
                cfg.dataset.fps,
                root=cfg.save_root,
                robot_type=robot.robot_type,
                features=dataset_features,
                use_videos=True,
                image_writer_processes=0,
                image_writer_threads=num_cameras,
            )
        logging.info("Saving replay data to %s", cfg.save_repo_id)

    robot.connect()

    if cfg.display_data and cfg.display_mode == "rerun":
        camera_names = list(getattr(cfg.robot, "cameras", {}).keys())
        send_so_arm_blueprint(motor_names=active_motor_names or None, camera_names=camera_names or None)

    encoding_ctx = VideoEncodingManager(save_dataset) if save_dataset is not None else nullcontext()

    # Replay must hit the dataset's own frame rate, or the trajectory plays back at the
    # wrong speed.  It writes nothing, so a missed deadline is a control-stability
    # problem only.
    timer = CycleTimer(dataset.fps, records_data=False)

    try:
        log_say("Replaying episode", cfg.play_sounds, blocking=True)
        with encoding_ctx:
            for idx in range(dataset.num_frames):
                timer.tick()

                with timer.section("read_frame"):
                    action_array = actions[idx][ACTION]
                    action = {}
                    for i, name in enumerate(dataset.features[ACTION]["names"]):
                        action[name] = action_array[i]

                with timer.section("observe"):
                    robot_obs = robot.get_observation()

                with timer.section("send"):
                    processed_action = robot_action_processor((action, robot_obs))
                    _ = robot.send_action(processed_action)

                # Process observations when saving or displaying.
                if cfg.display_data or save_dataset is not None:
                    with timer.section("telemetry"):
                        obs_processed = robot_observation_processor(robot_obs)
                        if save_dataset is not None:
                            observation_frame = build_dataset_frame(
                                save_dataset.features, obs_processed, prefix=OBS_STR
                            )
                            action_frame = build_dataset_frame(save_dataset.features, action, prefix=ACTION)
                            save_dataset.add_frame({**observation_frame, **action_frame, "task": cfg.save_task})
                        if cfg.display_data:
                            if active_motor_names and cfg.display_mode == "rerun":
                                img_obs = {k: v for k, v in obs_processed.items() if getattr(v, "ndim", 0) >= 2}
                                log_visualization_data(
                                    cfg.display_mode,
                                    observation=img_obs,
                                    action=action,
                                    compress_images=display_compressed_images,
                                )
                                log_motor_signals_to_rerun(obs_processed, active_motor_names)
                            else:
                                log_visualization_data(
                                    cfg.display_mode,
                                    observation=obs_processed,
                                    action=action,
                                    compress_images=display_compressed_images,
                                )

                if episode_ended(robot):
                    logging.info(
                        "Sim episode ended at frame %d of %d, stopping the replay", idx + 1, dataset.num_frames
                    )
                    break

                timer.wait()

            if save_dataset is not None:
                save_dataset.save_episode()
    finally:
        timer.log_run_summary()
        if save_dataset is not None:
            save_dataset.finalize()
        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)
        robot.disconnect()


def main():
    register_third_party_plugins()
    replay()


if __name__ == "__main__":
    main()
