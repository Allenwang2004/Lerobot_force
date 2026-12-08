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
Records a dataset via teleoperation.  This is a pure data-collection
tool — no policy inference.  For deploying trained policies, use
``lerobot-rollout`` instead.

Requires: pip install 'lerobot[core_scripts]'  (includes dataset + hardware + viz extras)

Example:

```shell
lerobot-record \\
    --robot.type=so100_follower \\
    --robot.port=/dev/tty.usbmodem58760431541 \\
    --robot.cameras="{laptop: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \\
    --robot.id=black \\
    --teleop.type=so100_leader \\
    --teleop.port=/dev/tty.usbmodem58760431551 \\
    --teleop.id=blue \\
    --dataset.repo_id=<my_username>/<my_dataset_name> \\
    --dataset.num_episodes=2 \\
    --dataset.single_task="Grab the cube" \\
    --dataset.streaming_encoding=true \\
    --dataset.encoder_threads=2 \\
    --display_data=true
```

To stream the data to Foxglove instead of Rerun, add ``--display_mode=foxglove`` (then connect the
Foxglove app to ``ws://127.0.0.1:8765``; override the port with ``--display_port=<port>``).

Example recording with bimanual so100:
```shell
lerobot-record \\
  --robot.type=bi_so_follower \\
  --robot.left_arm_config.port=/dev/tty.usbmodem5A460822851 \\
  --robot.right_arm_config.port=/dev/tty.usbmodem5A460814411 \\
  --robot.id=bimanual_follower \\
  --robot.left_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
    top: {"type": "opencv", "index_or_path": 3, "width": 640, "height": 480, "fps": 30},
  }' --robot.right_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
    front: {"type": "opencv", "index_or_path": 4, "width": 640, "height": 480, "fps": 30},
  }' \\
  --teleop.type=bi_so_leader \\
  --teleop.left_arm_config.port=/dev/tty.usbmodem5A460852721 \\
  --teleop.right_arm_config.port=/dev/tty.usbmodem5A460819811 \\
  --teleop.id=bimanual_leader \\
  --display_data=true \\
  --dataset.repo_id=${HF_USER}/bimanual-so-handover-cube \\
  --dataset.num_episodes=25 \\
  --dataset.single_task="Grab and handover the red cube to the other arm" \\
  --dataset.streaming_encoding=true \\
  --dataset.encoder_threads=2
```

Example recording with custom video encoding parameters:
```shell
lerobot-record \\
    --robot.type=so100_follower \\
    --robot.port=/dev/tty.usbmodem58760431541 \\
    --robot.cameras="{laptop: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \\
    --robot.id=black \\
    --teleop.type=so100_leader \\
    --teleop.port=/dev/tty.usbmodem58760431551 \\
    --teleop.id=blue \\
    --dataset.repo_id=<my_username>/<my_dataset_name> \\
    --dataset.num_episodes=2 \\
    --dataset.single_task="Grab the cube" \\
    --dataset.streaming_encoding=true \\
    --dataset.encoder_threads=2 \\
    --dataset.rgb_encoder.vcodec=h264 \\
    --dataset.rgb_encoder.preset=fast \\
    --dataset.rgb_encoder.extra_options={"tune": "film", "profile:v": "high", "bf": 2} \\
    --display_data=true
```
"""

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pprint import pformat
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.reachy2_camera import Reachy2CameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
from lerobot.configs import parser
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
    safe_stop_image_writer,
)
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
    bi_yam_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    sim_robot,
    so_follower,
    unitree_g1 as unitree_g1_robot,
    yam_follower,
)
from lerobot.robots.so_follower.dynamics.torque_estimator_processor import (
    get_so_motor_names,
    make_so_torque_pipeline_steps,
)
from lerobot.robots.so_follower.weight_sort_episode import (
    PICK_TASK,
    PLACE_TASKS,
    EndPoseCheck,
    FullEpisodeController,
    append_episode_entry,
    bin_for,
)
from lerobot.robots.utils import check_control_rate, episode_ended, start_episode
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_openarm_mini,
    bi_rebot_102_leader,
    bi_so_leader,
    homunculus,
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
from lerobot.teleoperators.keyboard import KeyboardTeleop
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.keyboard_input import init_keyboard_listener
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


def _prepare_episode_start(
    robot: Robot, teleop: Teleoperator, start_pose: dict[str, float], cfg: "RecordConfig", events: dict
) -> bool:
    """Bring the follower to ``start_pose`` holding the object and wait for the leader to match.

    Returns False when recording was stopped while waiting.
    """
    from lerobot.robots.so_follower.leader_alignment import move_joints_linear, wait_for_leader_alignment

    open_pose = {**start_pose, "gripper.pos": cfg.episode_start_gripper_open_pos}
    closed_pose = {**start_pose, "gripper.pos": cfg.episode_start_gripper_close_pos}
    move_joints_linear(robot, open_pose, fps=cfg.dataset.fps)
    while True:
        input("Put the object between the gripper fingers, then press Enter... ")
        move_joints_linear(robot, closed_pose, fps=cfg.dataset.fps)
        if float(robot.get_observation()["gripper.current_raw"]) > 10.0:  # E032: squeezing reads 18-28
            break
        logging.warning("The gripper is not squeezing anything; opening it again")
        move_joints_linear(robot, open_pose, fps=cfg.dataset.fps)
    print("Move the leader arm to match the follower (errors in deg, leader - follower):")
    return wait_for_leader_alignment(
        robot, teleop, tol_deg=cfg.leader_align_tol_deg, should_abort=lambda: events["stop_recording"]
    )


if TYPE_CHECKING:
    from lerobot.robots.so_follower.dynamics.weigh_routine import WeighRoutine


def _weigh_empty_reference(
    robot: Robot, teleop: Teleoperator, routine: "WeighRoutine", bottom: np.ndarray, cfg: "RecordConfig", events: dict
) -> dict[str, Any] | None:
    """Weigh the empty, closed gripper at the weigh pose (not recorded), then wait for the leader.

    Returns the stroke rows and run means (``weigh_means``, ``weigh_means_height``, see
    ``weighing_summaries``), or None when recording was stopped.
    """
    from lerobot.robots.so_follower.leader_alignment import read_goal_positions, wait_for_leader_alignment
    from lerobot.robots.so_follower.weight_sort_episode import weighing_summaries

    input("Empty reference: make sure the gripper holds nothing, then press Enter... ")
    routine.approach(bottom, start=read_goal_positions(robot))  # elbow from above, as every weighing
    summary = weighing_summaries(routine.run(bottom).frames, routine.cfg)
    logging.info("Empty reference: %s", {k: round(v, 4) for k, v in summary["weigh_means"].items()})
    print("Move the leader arm to match the follower (errors in deg, leader - follower):")
    if not wait_for_leader_alignment(
        robot, teleop, tol_deg=cfg.leader_align_tol_deg, should_abort=lambda: events["stop_recording"]
    ):
        return None
    return summary


def _ask_mass(masses_g: list[float]) -> float:
    """Ask the operator for the mass of the next box (one of ``masses_g``)."""
    while True:
        answer = input(f"Mass of this box in g {[int(m) if m.is_integer() else m for m in masses_g]}: ").strip()
        try:
            mass = float(answer)
        except ValueError:
            continue
        if mass in masses_g:
            return mass


def _resolve_dataset_create_root(dataset_root: str | Path | None) -> Path | None:
    """Use a fresh local root when the requested create-only root already exists.

    Always returns an expanded, absolute Path so that subsequent mkdir() and
    parquet write calls agree on the same filesystem location regardless of
    whether the caller passed a tilde path (``~/...``) or a relative path.
    """
    if dataset_root is None:
        return None

    root_path = Path(dataset_root).expanduser().resolve()
    if not root_path.exists():
        return root_path

    fallback_root = root_path.parent / f"{root_path.name}_recording_{time.strftime('%Y%m%d_%H%M%S')}"
    logging.warning(
        "Dataset root %s already exists; creating a new dataset at %s instead",
        root_path,
        fallback_root,
    )
    return fallback_root


@dataclass
class WeightSortRecordConfig:
    """Full weight-sorting episodes (one box each; robots/so_follower/weight_sort_episode.py).

    Off unless ``pose_file`` is set. Then every episode is: teleop pick -> the program moves to the
    weigh pose and runs the E033 weighing strokes (recorded) -> the follower holds until the leader
    matches it (not recorded) -> teleop place. Use with --dataset.single_task="Sort the object by
    weight", --estimation_method=ekf and --use_static_gate=false.
    """

    # Weigh pose saved by scripts/hpi_weigh_routine.py set_pose
    pose_file: str | None = None
    # (light, heavy) box masses in g; the operator types the mass of each box before its episode
    masses_g: list[float] = field(default_factory=lambda: [30.0, 50.0])
    # Bin of the heavy box ("left" or "right"); the light one goes to the other bin
    heavy_bin: str = "right"
    # Pick -> weighing hand-over: squeeze (gripper current) held this long, TCP this far above
    # its height when the squeeze started. Same values as the weight_sort rollout.
    min_gripper_current: float = 10.0
    grasp_hold_s: float = 0.5
    lift_min_m: float = 0.08
    # Weighing motion (2026-12-08): 2 strokes (E033: 3) and 0.5 s still before the first one (E033:
    # 2 s; the E033 readings were steady from the first 0.25 s). Stroke height, duration and holds
    # stay E033's. The weighing session of the rollout must use the same (hpi_weigh_routine.py
    # --n_strokes 2 --warmup_s 0.5).
    n_strokes: int = 2
    warmup_s: float = 0.5
    # Weigh the empty, closed gripper (not recorded) before the first episode and every N episodes.
    # 0 = never: recording starts directly, but the weight classifier
    # (scripts/hpi_train_weight_classifier.py) needs these references and cannot use the episodes.
    empty_reference_every: int = 10
    # Boxes per stack: episode i is box (i mod n) + 1 of its stack. The place of boxes 1..n-1 must
    # end at the next box's ready point above the stack, the last one at the rest pose (as in the
    # sim); the end key is refused until then (EndPoseCheck in weight_sort_episode.py).
    boxes_per_stack: int = 4
    check_end_pose: bool = True

    @property
    def enabled(self) -> bool:
        return self.pose_file is not None


@dataclass
class RecordConfig:
    robot: RobotConfig
    dataset: DatasetRecordConfig
    # Teleoperator to control the robot (required)
    teleop: TeleoperatorConfig | None = None
    # Display all cameras on screen
    display_data: bool = False
    # Visualization backend used when display_data is True: "rerun" or "foxglove".
    display_mode: str = "rerun"
    # For "rerun": IP of a remote server to send to. For "foxglove": interface to bind the WebSocket
    # server to (127.0.0.1 for local only, 0.0.0.0 for all interfaces).
    display_ip: str | None = None
    # For "rerun": port of the remote server. For "foxglove": port to bind the WebSocket server to.
    display_port: int | None = None
    # Whether to display compressed (JPEG) images instead of raw frames
    display_compressed_images: bool = False
    # Use vocal synthesis to read events.
    play_sounds: bool = True
    # Resume recording on an existing dataset.
    resume: bool = False
    # Enable physics-informed torque estimation (adds torque channels to dataset).
    # Robot ID and type are used to auto-load friction calibration.
    enable_torque_estimator: bool = True
    # Estimator backend: "ekf" (default; requires CasADi — auto-falls back to "lpf"
    # with numerical differentiation when CasADi is not installed) or "lpf".
    estimation_method: str = "ekf"
    # Sign applied to the gripper-frame fz to get tcp/press_force (N). +1 means
    # pushing the tool along its +z (wrist -> tip) reads positive; flip if not.
    press_axis_sign: float = 1.0
    # Live contact detection on tcp/press_force (shown in Rerun, saved as contact/*).
    # Off when None. off threshold defaults to half of on. The offset is re-zeroed
    # from the first 0.3 s, so keep the arm still in free space at start-up.
    contact_on_threshold_n: float | None = None
    contact_off_threshold_n: float | None = None
    # Static-friction gate of the torque estimator. None = auto (ON unless the friction
    # calibration has an identifiable load coefficient kappa). At standstill the gate
    # absorbs joint torque up to the breakaway friction, which hides small payloads;
    # set false to see static loads (e.g. weighing) at the cost of a friction offset.
    # Use the same setting at record and deploy time.
    use_static_gate: bool | None = None
    # Start every recorded episode from a saved pose (scripts/hpi_weigh_routine.py set_pose), for
    # "place" demonstrations that begin at the weighing pose: the follower moves there with the
    # gripper open, waits for the object (Enter), closes the gripper, then waits until the leader
    # matches the follower so recording starts without a jump. The follower keeps its torque.
    episode_start_pose_file: str | None = None
    episode_start_gripper_open_pos: float = 60.0
    episode_start_gripper_close_pos: float = 0.0
    # Leader/follower agreement (deg) required before an episode starts from the saved pose.
    leader_align_tol_deg: float = 3.0
    weight_sort: WeightSortRecordConfig = field(default_factory=WeightSortRecordConfig)

    def __post_init__(self):
        if self.teleop is None:
            raise ValueError(
                "A teleoperator is required for recording. "
                "Use --teleop.type=... to specify one. "
                "For policy-based deployment, use lerobot-rollout instead."
            )
        if self.weight_sort.enabled:
            if self.episode_start_pose_file is not None:
                raise ValueError("--weight_sort.pose_file and --episode_start_pose_file cannot be combined")
            if not self.enable_torque_estimator or self.estimation_method != "ekf" or self.use_static_gate is not False:
                raise ValueError("--weight_sort needs --enable_torque_estimator=true --estimation_method=ekf "
                                 "--use_static_gate=false (the weighing must match E033)")
            if self.weight_sort.heavy_bin not in ("left", "right") or len(self.weight_sort.masses_g) != 2:
                raise ValueError("--weight_sort.heavy_bin must be left or right and masses_g two values")


""" --------------- record_loop() data flow --------------------------
       [ Robot ]
           V
     [ robot.get_observation() ] ---> raw_obs
           V
     [ robot_observation_processor ] ---> processed_obs
           V
     [ Teleoperator ]
     |
     |  [teleop.get_action] -> raw_action
     |          |
     |          V
     | [teleop_action_processor]
     |          |
     '---> processed_teleop_action
                               V
                  [ robot_action_processor ] --> robot_action_to_send
                               V
                    [ robot.send_action() ] -- (Robot Executes)
                               V
                    ( Save to Dataset )
                               V
                  ( Rerun Log / Loop Wait )
"""


@safe_stop_image_writer
def record_loop(
    robot: Robot,
    events: dict[str, bool],
    fps: int,
    teleop_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs after teleop
    robot_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs before robot
    robot_observation_processor: RobotProcessorPipeline[
        RobotObservation, RobotObservation
    ],  # runs after robot
    dataset: LeRobotDataset | None = None,
    teleop: Teleoperator | list[Teleoperator] | None = None,
    control_time_s: float | None = None,
    single_task: str | None = None,
    display_data: bool = False,
    display_mode: str = "rerun",
    display_compressed_images: bool = False,
    timer: CycleTimer | None = None,
    motor_names: list[str] | None = None,
    controller: FullEpisodeController | None = None,
) -> None:
    """Drive the robot from the teleoperator at *fps*, optionally recording each frame.

    *timer* lets a caller that runs several phases — :func:`record` records one episode
    per call, with an unrecorded reset phase in between — keep one
    :class:`~lerobot.utils.cycle_timer.CycleTimer` across all of them, so the cadence
    statistics span the whole session and are reported per episode.  Without it each
    call gets a private timer: identical pacing and identical slow-loop warnings, just
    no end-of-run summary, since a single phase has no run to summarise.

    *controller* (weight sorting, :class:`FullEpisodeController`) can take the arm over from the
    leader each tick: scripted ticks send and record its action; paused ticks send its hold
    action, record nothing and do not count towards *control_time_s*.
    """
    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")
    if control_time_s is None:
        raise ValueError("`control_time_s` is required: it is how long the loop runs.")

    # Multi-teleop is LeKiwi-only: one arm leader plus a keyboard that drives the base.
    multi_teleop: tuple[Teleoperator, KeyboardTeleop] | None = None
    if isinstance(teleop, list):
        teleop_keyboard = next((t for t in teleop if isinstance(t, KeyboardTeleop)), None)
        teleop_arm = next(
            (
                t
                for t in teleop
                if isinstance(
                    t,
                    (
                        so_leader.SO100Leader
                        | so_leader.SO101Leader
                        | koch_leader.KochLeader
                        | omx_leader.OmxLeader
                    ),
                )
            ),
            None,
        )

        if not (teleop_arm and teleop_keyboard and len(teleop) == 2 and robot.name == "lekiwi_client"):
            raise ValueError(
                "For multi-teleop, the list must contain exactly one KeyboardTeleop and one arm teleoperator. Currently only supported for LeKiwi robot."
            )
        multi_teleop = (teleop_arm, teleop_keyboard)

    if timer is None:
        timer = CycleTimer(fps, records_data=dataset is not None)

    no_action_count = 0
    timestamp = 0.0
    paused_s = 0.0
    start_episode_t = time.perf_counter()
    while timestamp < control_time_s:
        tick_start = time.perf_counter()
        record_frame = dataset is not None
        # Checked before `tick()`: this iteration is not a control tick, so it should not
        # be timed as one.
        if events["exit_early"]:
            events["exit_early"] = False
            blocker = None
            if controller is not None and not (events["rerecord_episode"] or events["stop_recording"]):
                blocker = controller.end_blocker()
            if blocker is None:
                break
            print(f"\nNot ending yet: {blocker}. Press the end key again when there.")

        timer.tick()

        with timer.section("observe"):
            # Get robot observation
            obs = robot.get_observation()

        with timer.section("process_obs"):
            # Applies a pipeline to the raw robot observation, default is IdentityProcessor
            obs_processed = robot_observation_processor(obs)

            if dataset is not None:
                observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)

        with timer.section("teleop"):
            # Get action from teleop
            if isinstance(teleop, Teleoperator):
                act = teleop.get_action()
                if robot.name == "unitree_g1":
                    teleop.send_feedback(obs)

                # Applies a pipeline to the raw teleop action, default is IdentityProcessor
                act_processed_teleop = teleop_action_processor((act, obs))
                action_values = act_processed_teleop
                robot_action_to_send = robot_action_processor((act_processed_teleop, obs))
                if controller is not None:
                    # Wall time since the episode started, NOT minus paused_s: the alignment ticks are
                    # unrecorded (they add to paused_s), so the episode clock stands still during them,
                    # and the controller's "aligned for align_hold_s" check could never be met.
                    step = controller.step(obs_processed, act, tick_start - start_episode_t)
                    if step.mode != "teleop":
                        action_values = step.action
                        robot_action_to_send = robot_action_processor((step.action, obs))
                        record_frame = record_frame and step.mode == "script"

            elif multi_teleop is not None:
                arm_teleop, keyboard_teleop = multi_teleop
                arm_action = arm_teleop.get_action()
                arm_action = {f"arm_{k}": v for k, v in arm_action.items()}
                keyboard_action = keyboard_teleop.get_action()
                base_action = robot._from_keyboard_to_base_action(keyboard_action)  # type: ignore[attr-defined]
                act = {**arm_action, **base_action} if len(base_action) > 0 else arm_action
                act_processed_teleop = teleop_action_processor((act, obs))
                action_values = act_processed_teleop
                robot_action_to_send = robot_action_processor((act_processed_teleop, obs))
            else:
                robot_action_to_send = None
                no_action_count += 1
                if no_action_count == 1 or no_action_count % 10 == 0:
                    logging.warning(
                        "No teleoperator provided, skipping action generation. "
                        "This is likely to happen when resetting the environment without a teleop device. "
                        "The robot won't be at its rest position at the start of the next episode."
                    )

        # Nothing to send and nothing to record, but the phase still has to be paced and
        # still has to end: `continue`ing straight past the tail of the loop body used to
        # spin at full CPU speed on a `control_time_s` that never advanced.
        if robot_action_to_send is None:
            timer.wait()
            timestamp = time.perf_counter() - start_episode_t
            continue

        with timer.section("send"):
            # Send action to robot
            # Action can eventually be clipped using `max_relative_target`,
            # so action actually sent is saved in the dataset. action = postprocessor.process(action)
            # TODO(steven, pepijn, adil): we should use a pipeline step to clip the action, so the sent action is the action that we input to the robot.
            _sent_action = robot.send_action(robot_action_to_send)

        # Write to dataset
        if record_frame:
            with timer.section("record"):
                action_frame = build_dataset_frame(dataset.features, action_values, prefix=ACTION)
                frame = {**observation_frame, **action_frame, "task": single_task}
                dataset.add_frame(frame)

        if display_data:
            with timer.section("telemetry"):
                if motor_names and display_mode == "rerun":
                    # Cameras through the generic logger; motor signals through the
                    # organized joint/{motor}/... hierarchy of the SO-arm layout.
                    img_obs = {k: v for k, v in obs_processed.items() if getattr(v, "ndim", 0) >= 2}
                    log_visualization_data(
                        display_mode,
                        observation=img_obs,
                        action=action_values,
                        compress_images=display_compressed_images,
                    )
                    log_motor_signals_to_rerun(obs_processed, motor_names)
                else:
                    log_visualization_data(
                        display_mode,
                        observation=obs_processed,
                        action=action_values,
                        compress_images=display_compressed_images,
                    )

        # End the recorded episode when the sim robot's episode ends (success, failure or step limit).
        if dataset is not None and episode_ended(robot):
            break

        timer.wait()

        if dataset is not None and not record_frame:
            paused_s += time.perf_counter() - tick_start  # an unrecorded tick does not use episode time
        timestamp = time.perf_counter() - start_episode_t - paused_s


@parser.wrap()
def record(
    cfg: RecordConfig,
    teleop_action_processor: RobotProcessorPipeline | None = None,
    robot_action_processor: RobotProcessorPipeline | None = None,
    robot_observation_processor: RobotProcessorPipeline | None = None,
) -> LeRobotDataset:
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        init_visualization(
            cfg.display_mode, session_name="recording", ip=cfg.display_ip, port=cfg.display_port
        )
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    robot = make_robot_from_config(cfg.robot)
    check_control_rate(robot, cfg.dataset.fps, "--dataset.fps")
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None

    # Fall back to identity pipelines when the caller doesn't supply processors.
    if (
        teleop_action_processor is None
        or robot_action_processor is None
        or robot_observation_processor is None
    ):
        _t, _r, _o = make_default_processors()
        teleop_action_processor = teleop_action_processor or _t
        robot_action_processor = robot_action_processor or _r
        robot_observation_processor = robot_observation_processor or _o

    active_motor_names: list[str] = []
    if cfg.enable_torque_estimator:
        motor_names = get_so_motor_names(robot)
        if motor_names:
            robot_observation_processor.steps = list(robot_observation_processor.steps) + make_so_torque_pipeline_steps(
                motor_names,
                cfg.robot.type,
                robot.id,
                estimation_method=cfg.estimation_method,
                press_axis_sign=cfg.press_axis_sign,
                contact_on_threshold_n=cfg.contact_on_threshold_n,
                contact_off_threshold_n=cfg.contact_off_threshold_n,
                use_static_gate=cfg.use_static_gate,
            )
            active_motor_names = motor_names
            logging.info("Torque estimator pipeline enabled for %s", ", ".join(motor_names))
        else:
            logging.warning("enable_torque_estimator=true but required SO motor features not found")

    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(
                action=robot.action_features
            ),  # TODO(steven, pepijn): in future this should be come from teleop or policy
            use_videos=cfg.dataset.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.dataset.video,
        ),
    )

    dataset = None
    listener = None
    # One timer for the whole session, so its statistics describe the recording rather
    # than one episode's slice of it.  The reset phases below deliberately run on their
    # own private timers: they write no frames, so folding their ticks in would dilute
    # every number that answers "did I record at `fps`?".
    timer = CycleTimer(cfg.dataset.fps)

    try:
        if cfg.resume:
            num_cameras = len(robot.cameras) if hasattr(robot, "cameras") else 0
            dataset = LeRobotDataset.resume(
                cfg.dataset.repo_id,
                root=Path(cfg.dataset.root).expanduser().resolve() if cfg.dataset.root else None,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
                image_writer_processes=cfg.dataset.num_image_writer_processes if num_cameras > 0 else 0,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras
                if num_cameras > 0
                else 0,
            )
            sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, dataset_features)
        else:
            # Reject eval_ prefix — for policy evaluation use lerobot-rollout
            repo_name = cfg.dataset.repo_id.split("/", 1)[-1]
            if repo_name.startswith("eval_"):
                raise ValueError(
                    "Dataset names starting with 'eval_' are reserved for policy evaluation. "
                    "lerobot-record is for data collection only. Use lerobot-rollout for policy deployment."
                )
            cfg.dataset.stamp_repo_id()
            num_cameras = len(robot.cameras)  # type: ignore[attr-defined]
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=_resolve_dataset_create_root(cfg.dataset.root),
                robot_type=robot.robot_type,
                features=dataset_features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )

        # Connect the teleoperator before the robot so the robot isn't left idle (and possibly
        # tripping a firmware watchdog) during teleop init. Matches lerobot_teleoperate.py.
        if teleop is not None:
            teleop.connect()
        robot.connect()

        if cfg.display_data and cfg.display_mode == "rerun":
            camera_names = list(getattr(cfg.robot, "cameras", {}).keys())
            send_so_arm_blueprint(motor_names=active_motor_names or None, camera_names=camera_names or None)

        listener, events = init_keyboard_listener()

        start_pose = None
        if cfg.episode_start_pose_file is not None:
            from lerobot.robots.so_follower.leader_alignment import load_pose_file

            if not isinstance(teleop, Teleoperator):
                raise ValueError("--episode_start_pose_file needs exactly one teleoperator (the leader arm)")
            start_pose = load_pose_file(cfg.episode_start_pose_file, robot_id=cfg.robot.id)

        sort = cfg.weight_sort
        controller = None
        if sort.enabled:
            from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
            from lerobot.robots.so_follower.dynamics.weigh_routine import (
                WeighRoutine,
                WeighRoutineConfig,
                solve_stroke_top,
                tcp_jacobian_z,
            )
            from lerobot.robots.so_follower.leader_alignment import SO_MOTORS, load_pose_file

            if not isinstance(teleop, Teleoperator):
                raise ValueError("--weight_sort needs exactly one teleoperator (the leader arm)")
            weigh_cfg = WeighRoutineConfig(
                n_strokes=sort.n_strokes, warmup_s=sort.warmup_s, fps=float(cfg.dataset.fps)
            )
            pin_ctx = build_pinocchio_context(cfg.robot.type)
            pose = load_pose_file(sort.pose_file, robot_id=cfg.robot.id)
            weigh_pose = np.array([pose[f"{m}.pos"] for m in SO_MOTORS], dtype=float)
            controller = FullEpisodeController(
                weigh_pose=weigh_pose,
                tcp_z=lambda q: float(tcp_jacobian_z(q, pin_ctx)[0][2]),
                stroke_top=lambda q: solve_stroke_top(q, weigh_cfg.stroke_height_m, pin_ctx, weigh_cfg),
                weigh=weigh_cfg,
                min_gripper_current=sort.min_gripper_current,
                grasp_hold_s=sort.grasp_hold_s,
                lift_min_m=sort.lift_min_m,
                align_tol_deg=cfg.leader_align_tol_deg,
                end_pose=(
                    EndPoseCheck(lambda q: tcp_jacobian_z(q, pin_ctx)[0]) if sort.check_end_pose else None
                ),
            )
            routine = WeighRoutine(robot, robot_observation_processor, pin_ctx, weigh_cfg)
            empty_bottom = weigh_pose.copy()
            empty_bottom[5] = cfg.episode_start_gripper_close_pos
            session = time.strftime("%Y%m%d_%H%M%S")
            empty_reference: dict | None = None
            empty_count = 0
            episodes_since_empty = 0

        if not cfg.dataset.streaming_encoding:
            logging.info(
                "Streaming encoding is disabled. If you have capable hardware, consider enabling it for way faster episode saving. --dataset.streaming_encoding=true --dataset.encoder_threads=2 # --dataset.rgb_encoder.vcodec=auto. More info in the documentation: https://huggingface.co/docs/lerobot/streaming_video_encoding"
            )

        with VideoEncodingManager(dataset):
            recorded_episodes = 0
            while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
                episode_index = dataset.num_episodes
                start_episode(robot)
                if start_pose is not None:
                    if not _prepare_episode_start(robot, teleop, start_pose, cfg, events):
                        break
                    timer.restart()  # the preparation is not loop time
                if controller is not None:
                    if sort.empty_reference_every > 0 and (
                        empty_reference is None or episodes_since_empty >= sort.empty_reference_every
                    ):
                        empty_reference = _weigh_empty_reference(robot, teleop, routine, empty_bottom, cfg, events)
                        if empty_reference is None:
                            break
                        append_episode_entry(dataset.root, {
                            "kind": "empty_reference", "session": session, "index": empty_count,
                            **empty_reference, "weigh": asdict(weigh_cfg),
                        })
                        empty_count += 1
                        episodes_since_empty = 0
                    mass_g = _ask_mass(sort.masses_g)
                    is_heavy, bin_name = bin_for(mass_g, tuple(sort.masses_g), sort.heavy_bin)
                    print(f"{'Heavy' if is_heavy else 'Light'} box: place it in the {bin_name.upper()} bin.")
                    box = episode_index % sort.boxes_per_stack
                    last_box = box == sort.boxes_per_stack - 1
                    print(f"Box {box + 1}/{sort.boxes_per_stack} of the stack: after the place, end at "
                          + ("the REST pose." if last_box else "the next box's ready point above the stack."))
                    controller.start_episode(last_box=last_box)
                    frames_before = dataset.meta.total_frames
                    timer.restart()  # the prompts are not loop time
                log_say(f"Recording episode {episode_index}", cfg.play_sounds)
                record_loop(
                    robot=robot,
                    events=events,
                    fps=cfg.dataset.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    teleop=teleop,
                    dataset=dataset,
                    control_time_s=cfg.dataset.episode_time_s,
                    single_task=cfg.dataset.single_task,
                    display_data=cfg.display_data,
                    display_mode=cfg.display_mode,
                    display_compressed_images=display_compressed_images,
                    timer=timer,
                    motor_names=active_motor_names or None,
                    controller=controller,
                )
                entry = None
                if controller is not None:
                    if controller.phase not in ("pick", "place"):
                        # Ended while the program held the arm: hand back only once the leader matches,
                        # otherwise the follower would jump to the leader in the reset phase.
                        from lerobot.robots.so_follower.leader_alignment import wait_for_leader_alignment

                        print("\nThe episode ended while the program held the arm. Match the leader to the follower:")
                        wait_for_leader_alignment(robot, teleop, tol_deg=cfg.leader_align_tol_deg)
                    if not events["rerecord_episode"] and controller.phase == "place":
                        blocker = controller.end_blocker()
                        if blocker is not None:
                            logging.warning("Episode time ran out before the end pose (%s); it is discarded. "
                                            "Raise --dataset.episode_time_s if this repeats.", blocker)
                            events["rerecord_episode"] = True
                    if not events["rerecord_episode"]:
                        entry = controller.finish_episode()
                        if entry is None:
                            logging.warning("The episode ended before the place started; it is discarded")
                            events["rerecord_episode"] = True

                # Execute a few seconds without recording to give time to manually reset the environment
                # Skip reset for the last episode to be recorded
                if not events["stop_recording"] and (
                    (recorded_episodes < cfg.dataset.num_episodes - 1) or events["rerecord_episode"]
                ):
                    log_say("Reset the environment", cfg.play_sounds)

                    record_loop(
                        robot=robot,
                        events=events,
                        fps=cfg.dataset.fps,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        teleop=teleop,
                        control_time_s=cfg.dataset.reset_time_s,
                        single_task=cfg.dataset.single_task,
                        display_data=cfg.display_data,
                        display_mode=cfg.display_mode,
                        display_compressed_images=display_compressed_images,
                        motor_names=active_motor_names or None,
                    )

                if events["rerecord_episode"]:
                    log_say("Re-record episode", cfg.play_sounds)
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    timer.log_episode_summary("discarded episode")
                    timer.restart()
                    continue

                dataset.save_episode()
                recorded_episodes += 1
                if entry is not None:
                    saved = dataset.meta.total_frames - frames_before
                    if saved != entry["length"]:
                        raise RuntimeError(f"Episode {episode_index}: {saved} frames saved, controller counted "
                                           f"{entry['length']}; the segments would be wrong")
                    append_episode_entry(dataset.root, {
                        "kind": "episode", "episode_index": episode_index, "session": session,
                        "empty_reference_index": empty_count - 1, "mass_g": mass_g, "is_heavy": is_heavy,
                        "bin": bin_name, "task": cfg.dataset.single_task,
                        "split_tasks": {"pick": PICK_TASK, "place": PLACE_TASKS[bin_name]}, **entry,
                    })
                    episodes_since_empty += 1
                # Close the window on the episode just saved.  The digest is emitted on
                # the next episode's first tick, so the reset phase, `save_episode` and
                # the spoken prompts in between are excluded from the cadence instead of
                # being charged to whichever episode they sit next to.  `restart()` then
                # exempts that first tick, whose cameras have been idle for seconds.
                timer.log_episode_summary(f"episode {episode_index}")
                timer.restart()
    finally:
        # First, and in `finally`: ^C is how most recording sessions end, and the summary
        # is most useful before the video encoding and the hub upload scroll it away.
        timer.log_run_summary()

        log_say("Stop recording", cfg.play_sounds, blocking=True)

        if dataset:
            dataset.finalize()

        if robot.is_connected:
            robot.disconnect()
        if teleop and teleop.is_connected:
            teleop.disconnect()

        if listener is not None:
            listener.stop()

        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)

        if cfg.dataset.push_to_hub:
            if dataset and dataset.num_episodes > 0:
                dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
            else:
                logging.warning("No episodes saved — skipping push to hub")

        log_say("Exiting", cfg.play_sounds)
    return dataset


def main():
    register_third_party_plugins()
    record()


if __name__ == "__main__":
    main()
