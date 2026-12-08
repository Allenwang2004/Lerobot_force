#!/usr/bin/env python
"""Weight sorting without a policy: replayed pick, scripted weighing, replayed place.

Fallback A of docs/project/THOR_TODO.md section 10.2. Same trial loop and outputs as
``scripts/hpi_sort_by_weight.py`` (src/lerobot/rollout/strategies/weight_sort.py), but both
phases replay recorded episodes, so no checkpoint, GPU or camera is needed. The object must be
placed where it was in the replayed pick episode.

    python scripts/hpi_sort_by_weight_scripted.py \\
      --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \\
      --strategy.weigh_session_dir=outputs/weigh_routine/<session with empty + baseline runs> \\
      --strategy.heavy_bin=left \\
      --strategy.replay_repo_id=<hf user>/weight_sort --strategy.replay_root=~/datasets/weight_sort \\
      --strategy.pick_episode=<i> --strategy.place_left_episode=<j> --strategy.place_right_episode=<k>

For a stack of objects (one pick clip per level), give the pick clips in order instead of
--strategy.pick_episode; trial i replays the i-th one and the run ends after the last:

      --strategy.pick_episodes='[0,4,5,6]'

When boxes stack up in each bin, give one place clip per box already in the bin (the n-th box
into a bin replays its n-th clip) instead of --strategy.place_left/right_episode:

      --strategy.place_left_episodes='[L1,L2]' --strategy.place_right_episodes='[R1,R2]'

--display_data=true shows the run in Rerun (the SO-arm layout: joints, and during the weighing
the estimated forces in the Contact tab); --display_ip / --display_port send it to a remote viewer.

The arm returns to where it was at connect before the program exits (also on Ctrl+C), then
torque is released, so start with the arm resting in its home pose.
"""

import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Event
from types import SimpleNamespace
from typing import Any, cast

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401  (registers --robot.cameras type "opencv")
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.robots import RobotConfig, make_robot_from_config, so_follower  # noqa: F401
from lerobot.rollout.context import HardwareContext, RolloutContext
from lerobot.rollout.robot_wrapper import ThreadSafeRobot
from lerobot.rollout.strategies.weight_sort import WeightSortStrategy, WeightSortStrategyConfig
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)


@dataclass
class RunRecordConfig:
    """Record the run as full weight-sort episodes (weight_sort_run_recorder.py). Off while repo_id is
    empty. Needs --strategy.true_masses_g (the labels) and, for video, --robot.cameras."""

    repo_id: str = ""  # e.g. local/weight_sort_auto
    root: str | None = None  # e.g. ~/datasets/weight_sort_auto
    resume: bool = False  # append to an existing dataset
    fps: int = 30
    video: bool = True
    streaming_encoding: bool = True
    encoder_threads: int | None = 2
    image_writer_threads_per_camera: int = 4
    masses_g: list[float] = field(default_factory=lambda: [30.0, 50.0])  # (light, heavy) of the boxes

    @property
    def enabled(self) -> bool:
        return bool(self.repo_id)


@dataclass
class ScriptedSortConfig:
    robot: RobotConfig
    strategy: WeightSortStrategyConfig = field(
        default_factory=lambda: WeightSortStrategyConfig(pick_source="replay", place_source="replay")
    )
    display_data: bool = False  # show the run in Rerun
    display_ip: str | None = None  # remote Rerun viewer
    display_port: int | None = None
    record: RunRecordConfig = field(default_factory=RunRecordConfig)


def log_rerun_observation(observation: dict[str, Any]) -> None:
    from lerobot.robots.so_follower.leader_alignment import SO_MOTORS
    from lerobot.utils.rerun_visualization import log_motor_signals_to_rerun

    log_motor_signals_to_rerun(observation, list(SO_MOTORS))


def log_rerun_action(observation: dict[str, Any], action: dict[str, Any]) -> None:
    import rerun as rr

    for key, value in action.items():
        rr.log(f"action/{key}", rr.Scalars(float(value)))


class ObservedRobot:
    """Forwards everything to ``robot``. Every observation read goes to ``observation_hooks``; after
    every action sent (the replays only send) it reads a fresh observation, which goes to the
    observation hooks and, with the action, to ``tick_hooks`` (Rerun, the run recorder)."""

    def __init__(self, robot: Any):
        self._robot = robot
        self.observation_hooks: list[Any] = []
        self.tick_hooks: list[Any] = []

    def get_observation(self) -> dict[str, Any]:
        observation = self._robot.get_observation()
        for hook in self.observation_hooks:
            hook(observation)
        return observation

    def send_action(self, action: dict[str, Any]) -> Any:
        sent = self._robot.send_action(action)
        observation = self.get_observation()
        for hook in self.tick_hooks:
            hook(observation, action)
        return sent

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)


def make_run_dataset(robot: Any, cfg: RunRecordConfig) -> tuple[Any, Any]:
    """(dataset, observation pipeline) with the features of ``lerobot-record --weight_sort``: the
    robot observation through the EKF torque-estimator pipeline (static gate off), joint actions."""
    from pathlib import Path

    from lerobot.datasets import LeRobotDataset, aggregate_pipeline_dataset_features, create_initial_features
    from lerobot.processor import make_default_processors
    from lerobot.robots.so_follower.dynamics.torque_estimator_processor import (
        get_so_motor_names,
        make_so_torque_pipeline_steps,
    )
    from lerobot.utils.feature_utils import combine_feature_dicts

    teleop_action_processor, _, observation_pipeline = make_default_processors()
    motor_names = get_so_motor_names(robot)
    if not motor_names:
        raise ValueError("Recording needs an SO follower with current/load features (torque estimator)")
    observation_pipeline.steps = list(observation_pipeline.steps) + make_so_torque_pipeline_steps(
        motor_names, robot.config.type, robot.id, estimation_method="ekf", use_static_gate=False
    )
    features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=cfg.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=observation_pipeline,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.video,
        ),
    )
    root = Path(cfg.root).expanduser() if cfg.root else None
    n_cameras = len(getattr(robot, "cameras", {}) or {})
    writer = {
        "image_writer_threads": cfg.image_writer_threads_per_camera * n_cameras,
        "streaming_encoding": cfg.streaming_encoding,
        "encoder_threads": cfg.encoder_threads,
    }
    if cfg.resume:
        dataset = LeRobotDataset.resume(cfg.repo_id, root=root, **writer)
        if set(dataset.features) != set(features) and not set(features) <= set(dataset.features):
            raise ValueError("The existing dataset's features differ from this run's (cameras? robot?)")
    else:
        if root is not None and root.exists():
            raise FileExistsError(f"{root} exists: use --record.resume=true to append, or another --record.root")
        dataset = LeRobotDataset.create(cfg.repo_id, cfg.fps, root=root, robot_type=robot.robot_type,
                                        features=features, use_videos=cfg.video, **writer)
    return dataset, observation_pipeline


def attach_recorder(strategy: Any, recorder: Any, cfg: "ScriptedSortConfig") -> None:
    """Hook the recorder into the strategy's phases (after setup())."""
    from lerobot.robots.so_follower.weight_sort_episode import bin_for

    masses = tuple(cfg.record.masses_g)
    pick, place, finish_trial = strategy._pick, strategy._place, strategy._finish_trial
    approach, run = strategy._routine.approach, strategy._routine.run

    def recorded_pick(ctx, timer, trial=0):
        mass = cfg.strategy.true_masses_g[trial]
        is_heavy, bin_name = bin_for(mass, masses, cfg.strategy.heavy_bin)
        recorder.start_episode(mass, is_heavy, bin_name)
        return pick(ctx, timer, trial)

    def recorded_approach(*args, **kwargs):
        recorder.mark("to_weigh")
        return approach(*args, **kwargs)

    def recorded_run(*args, **kwargs):
        if not recorder.active:  # empty-gripper weighing
            result = run(*args, **kwargs)
            recorder.add_empty_reference(result)
            return result
        recorder.mark("weigh")
        result = run(*args, **kwargs)
        recorder.set_weighing(result)
        return result

    def recorded_place(ctx, timer, bin_name):
        recorder.mark("place")
        source = place(ctx, timer, bin_name)
        recorder.finish_episode(bin_name)
        return source

    def recorded_finish_trial(*args, **kwargs):
        recorder.discard("the box was not placed (pick failed, grasp lost or bin full)")
        return finish_trial(*args, **kwargs)

    strategy._pick, strategy._place, strategy._finish_trial = recorded_pick, recorded_place, recorded_finish_trial
    strategy._routine.approach, strategy._routine.run = recorded_approach, recorded_run


def replay_only(strategy: WeightSortStrategyConfig) -> WeightSortStrategyConfig:
    """Force both phases to replay.

    The default factory above is not enough: as soon as any ``--strategy.*`` flag is given, draccus
    rebuilds the strategy config from the class defaults (``pick_source = place_source = "policy"``).
    """
    if "policy" in (strategy.pick_source, strategy.place_source):
        logger.info("This script replays both phases: pick_source and place_source set to 'replay'")
    strategy.pick_source = strategy.place_source = "replay"
    return strategy


@parser.wrap()
def sort_scripted(cfg: ScriptedSortConfig) -> None:
    replay_only(cfg.strategy)
    if cfg.record.enabled:
        n_trials = len(cfg.strategy.pick_episodes)
        if len(cfg.strategy.true_masses_g) < n_trials:
            raise ValueError(f"--record needs --strategy.true_masses_g for all {n_trials} boxes (the labels)")
        if not cfg.robot.cameras:
            logger.warning("Recording without cameras (--robot.cameras): the dataset has no video")
    robot = make_robot_from_config(cfg.robot)
    dataset = recorder = None
    if cfg.record.enabled:
        import time

        from lerobot.robots.so_follower.weight_sort_run_recorder import RunRecorder

        dataset, observation_pipeline = make_run_dataset(robot, cfg.record)
    robot.connect()
    observed = ObservedRobot(robot)
    if cfg.display_data:
        from lerobot.robots.so_follower.leader_alignment import SO_MOTORS
        from lerobot.utils.rerun_visualization import init_rerun, send_so_arm_blueprint

        init_rerun(session_name="weight_sort", ip=cfg.display_ip, port=cfg.display_port)
        send_so_arm_blueprint(motor_names=list(SO_MOTORS), camera_names=list(cfg.robot.cameras) or None)
        observed.observation_hooks.append(log_rerun_observation)
        observed.tick_hooks.append(log_rerun_action)
    wrapper = ThreadSafeRobot(observed)
    initial = {k: float(v) for k, v in wrapper.get_observation().items() if k.endswith(".pos")}
    hardware = HardwareContext(wrapper, None, initial)
    # With no policy phase the strategy reads only the robot config, the shutdown event and the hardware.
    ctx = cast(
        RolloutContext,
        SimpleNamespace(
            runtime=SimpleNamespace(cfg=SimpleNamespace(robot=cfg.robot), shutdown_event=Event()),
            hardware=hardware,
        ),
    )
    strategy = WeightSortStrategy(cfg.strategy)
    encoding: Any = nullcontext()
    if dataset is not None:
        from lerobot.datasets import VideoEncodingManager

        encoding = VideoEncodingManager(dataset)  # finalizes the dataset on exit, also on Ctrl+C
    with encoding:
        try:
            strategy.setup(ctx)
            if cfg.display_data:  # the weighing's estimator outputs: forces in the Contact tab
                strategy.set_weigh_observer(log_rerun_observation)
            if dataset is not None:
                recorder = RunRecorder(dataset, observation_pipeline, strategy._routine.cfg,
                                       session=time.strftime("%Y%m%d_%H%M%S"))
                observed.tick_hooks.append(recorder.on_tick)
                attach_recorder(strategy, recorder, cfg)
                logger.info("Recording to %s (%d episodes already there)", dataset.root, dataset.num_episodes)
            strategy.run(ctx)
        except KeyboardInterrupt:
            logger.warning("Interrupted")
        finally:
            if recorder is not None:
                recorder.discard("the run stopped during this box")
                logger.info("Recording: %d episodes saved, %d discarded; dataset %s",
                            recorder.saved, recorder.discarded, dataset.root)
            if wrapper.hardware_failure is None:
                WeightSortStrategy.return_to_initial_position(hardware)
            robot.disconnect()


def main() -> None:
    init_logging()
    sort_scripted()


if __name__ == "__main__":
    main()
