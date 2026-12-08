"""Weight-sorting rollout: the policy picks, a scripted routine weighs, the policy places.

One trial (docs/project/TODO_weight_sorting.md, docs/project/THOR_TODO.md section 10):

1. Policy, instruction ``pick_task``. Ends when the gripper squeezes something
   (``gripper.current_raw`` above a threshold) for ``grasp_hold_s`` and the TCP has risen
   ``lift_min_m`` above its height when the squeeze started; fails after ``pick_timeout_s``.
2. Program: inference is paused and the policy's queued actions are dropped; the arm moves to
   the weighing pose and runs the weighing motion of ``scripts/hpi_weigh_routine.py``; the
   reading is compared with the baseline item of a weighing session (HEAVIER / LIGHTER).
3. Policy, instruction ``place_left_task`` or ``place_right_task`` for ``place_duration_s``,
   starting from the weighing pose, as in the recorded place demonstrations.
4. Program: back to the initial position; wait for the next object.

An empty-gripper reference is weighed at the start and every ``empty_reference_every`` trials,
because the reading drifts between sessions (E032).

Fallbacks (THOR_TODO.md section 10.2): ``pick_source`` and ``place_source`` can each be
``"replay"`` instead of ``"policy"``; that phase then replays one episode of the recorded dataset
(``trajectory_replay.py``). A replayed pick succeeds when, at the end of the clip, the gripper
squeezes and the TCP is ``lift_min_m`` above where the clip started (pass a smaller
``--strategy.lift_min_m`` if the recorded clips lift less).

Run through ``scripts/hpi_sort_by_weight.py`` (``lerobot-rollout`` with a policy for at least one
phase), or ``scripts/hpi_sort_by_weight_scripted.py`` when both phases are replayed (no policy).
"""

from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.processor import TransitionKey
from lerobot.robots.so_follower.weight_sort_episode import GraspDetector
from lerobot.utils.cycle_timer import CycleTimer

from ..configs import RolloutStrategyConfig
from ..context import RolloutContext
from .base import BaseStrategy
from .core import send_next_action

logger = logging.getLogger(__name__)

BINS = ("left", "right")
SOURCES = ("policy", "replay")


@RolloutStrategyConfig.register_subclass("weight_sort")
@dataclass
class WeightSortStrategyConfig(RolloutStrategyConfig):
    """Settings of the weight-sorting rollout (see the module docstring)."""

    # Weighing session of scripts/hpi_weigh_routine.py with >= 2 baseline runs (E033 or the same
    # day). Its weigh pose and motion settings are reused so readings stay comparable.
    weigh_session_dir: str = ""
    classify_feature: str = "fz_slef"
    n_sigma: float = 2.0
    # Weigh again when the verdict is UNSURE; after the last attempt the sign decides.
    max_weigh_attempts: int = 2
    heavy_bin: str = "left"
    gripper_close_pos: float = 0.0  # commanded while weighing, as in the weighing session
    holding_min_gripper_current: float = 10.0  # E032: idle 0-5, squeezing 18-28
    empty_reference_every: int = 10

    # "split": three instructions (pick / place left / place right), method A.
    # "full": one instruction ``full_task`` for pick and place, with (weighed, is_heavy) appended to
    # observation.state for the policy (method B1; trained on hpi_weight_sort_dataset.py flags).
    episode_format: str = "split"
    full_task: str = "Sort the object by weight"
    # Light/heavy classifier (scripts/hpi_train_weight_classifier.py model.json). Empty = the
    # midpoint / baseline threshold of the weighing session.
    classifier_path: str = ""
    # Weigh with the gripper target the policy left (as in the full-episode recordings, where the
    # operator's grip is kept); False closes it to gripper_close_pos as in E033.
    keep_grip_while_weighing: bool = True
    # Who weighs in the full format: "script" (the program takes over after the lift, as recorded)
    # or "policy" (the policy moves to the weigh pose and makes one stroke itself, trained on
    # ``hpi_weight_sort_dataset.py flags --keep_strokes 1``; the program only watches the TCP height,
    # cuts the stroke by height and asks the classifier, which must use --segmentation height).
    weigh_by: str = "script"
    policy_weigh_timeout_s: float = 20.0  # from the arrival at the weigh pose to the end of the stroke
    policy_episode_timeout_s: float = 90.0  # whole pick-weigh-place episode

    pick_task: str = "Pick up the object"
    place_left_task: str = "Place the object in the left bin"
    place_right_task: str = "Place the object in the right bin"
    pick_timeout_s: float = 30.0
    grasp_hold_s: float = 0.5
    lift_min_m: float = 0.08  # same as the recorded demos: 8 cm above the TCP height at the grasp
    place_duration_s: float = 15.0

    # "policy" or "replay" (one recorded episode; for replay the object must sit where it was then)
    pick_source: str = "policy"
    place_source: str = "policy"
    replay_repo_id: str = ""  # dataset holding the episodes to replay, e.g. <user>/weight_sort
    replay_root: str | None = None
    pick_episode: int = -1  # the same pick clip for every trial
    # One pick clip per trial, in order (e.g. a stack of boxes, top to bottom: trial i replays
    # pick_episodes[i]); the run ends after the last one. Use instead of pick_episode.
    pick_episodes: list[int] = field(default_factory=list)
    place_left_episode: int = -1
    place_right_episode: int = -1
    # Per bin, one place clip per box already in it, e.g. '[L1,L2]': the first box sorted left
    # replays L1, the second L2 (stacked on the first). A bin whose list is used up stops the run.
    # Use instead of place_left_episode / place_right_episode.
    place_left_episodes: list[int] = field(default_factory=list)
    place_right_episodes: list[int] = field(default_factory=list)
    replay_approach_speed_deg_s: float = 20.0  # move to the clip's first frame at this speed

    n_trials: int = 0  # 0 = until "q" at the prompt
    # No keyboard prompts: the empty reference is weighed without waiting for Enter (the gripper is
    # empty at the start and after every place) and the trials run back to back. Needs a definite
    # end: --strategy.pick_episodes (replayed picks) or --strategy.n_trials. Ctrl+C still stops.
    auto: bool = False
    # Optional true mass (g) of each trial in order, e.g. the stack top to bottom: written to
    # trials.csv so the verdicts can be scored without typing the mass at the prompt.
    true_masses_g: list[float] = field(default_factory=list)
    output_dir: str = "outputs/weight_sort"

    @property
    def uses_policy(self) -> bool:
        return "policy" in (self.pick_source, self.place_source)

    def pick_clip_name(self, trial: int) -> str:
        """Clip replayed by the pick phase of ``trial``: ``pick`` or ``pick_<trial>`` (pick_episodes)."""
        return f"pick_{trial}" if self.pick_episodes else "pick"

    def place_episodes(self, bin_name: str) -> list[int]:
        return self.place_left_episodes if bin_name == "left" else self.place_right_episodes

    def place_clip_name(self, bin_name: str, n_in_bin: int) -> str:
        """Clip replayed to put a box into ``bin_name`` that already holds ``n_in_bin`` boxes:
        ``place_<bin>`` or, with a per-bin list, ``place_<bin>_<n_in_bin>``."""
        return f"place_{bin_name}_{n_in_bin}" if self.place_episodes(bin_name) else f"place_{bin_name}"

    def replay_episodes(self) -> dict[str, int]:
        """Episode index per replayed clip: ``pick`` (or ``pick_0``, ``pick_1``, ... with
        ``pick_episodes``), ``place_left`` / ``place_right`` (or ``place_left_0``, ... with the
        per-bin lists)."""
        episodes = {}
        if self.pick_source == "replay":
            if self.pick_episodes:
                episodes.update({f"pick_{i}": e for i, e in enumerate(self.pick_episodes)})
            else:
                episodes["pick"] = self.pick_episode
        if self.place_source == "replay":
            for bin_name in BINS:
                listed = self.place_episodes(bin_name)
                if listed:
                    episodes.update({f"place_{bin_name}_{i}": e for i, e in enumerate(listed)})
                else:
                    episodes[f"place_{bin_name}"] = getattr(self, f"place_{bin_name}_episode")
        return episodes

    def validate(self) -> None:
        """Checked in setup() rather than __post_init__, so draccus can build a default instance."""
        if not self.weigh_session_dir:
            raise ValueError("--strategy.weigh_session_dir is required (a hpi_weigh_routine.py session)")
        if self.heavy_bin not in BINS:
            raise ValueError(f"--strategy.heavy_bin must be one of {BINS}")
        if self.max_weigh_attempts < 1:
            raise ValueError("--strategy.max_weigh_attempts must be >= 1")
        for name in ("pick_source", "place_source"):
            if getattr(self, name) not in SOURCES:
                raise ValueError(f"--strategy.{name} must be one of {SOURCES}")
        if self.pick_episodes:
            if self.pick_source != "replay":
                raise ValueError("--strategy.pick_episodes needs --strategy.pick_source=replay")
            if self.pick_episode >= 0:
                raise ValueError("Set either --strategy.pick_episode or --strategy.pick_episodes, not both")
            if any(e < 0 for e in self.pick_episodes):
                raise ValueError(f"--strategy.pick_episodes must be episode indices >= 0, got {self.pick_episodes}")
        for bin_name in BINS:
            listed = self.place_episodes(bin_name)
            if not listed:
                continue
            flag = f"--strategy.place_{bin_name}_episodes"
            if self.place_source != "replay":
                raise ValueError(f"{flag} needs --strategy.place_source=replay")
            if getattr(self, f"place_{bin_name}_episode") >= 0:
                raise ValueError(f"Set either --strategy.place_{bin_name}_episode or {flag}, not both")
            if any(e < 0 for e in listed):
                raise ValueError(f"{flag} must be episode indices >= 0, got {listed}")
        if self.episode_format not in ("split", "full"):
            raise ValueError("--strategy.episode_format must be split or full")
        if self.episode_format == "full" and (self.pick_source, self.place_source) != ("policy", "policy"):
            raise ValueError("--strategy.episode_format=full needs the policy for pick and place")
        if self.auto and not (self.n_trials > 0 or (self.pick_source == "replay" and self.pick_episodes)):
            raise ValueError(
                "--strategy.auto=true needs a definite end: --strategy.pick_episodes (replayed picks) "
                "or --strategy.n_trials"
            )
        if any(m <= 0 for m in self.true_masses_g):
            raise ValueError(f"--strategy.true_masses_g must be masses in g > 0, got {self.true_masses_g}")
        if self.weigh_by not in ("script", "policy"):
            raise ValueError("--strategy.weigh_by must be script or policy")
        if self.weigh_by == "policy":
            if self.episode_format != "full":
                raise ValueError("--strategy.weigh_by=policy needs --strategy.episode_format=full")
            if not self.classifier_path:
                raise ValueError(
                    "--strategy.weigh_by=policy needs --strategy.classifier_path (segmentation height)"
                )
        episodes = self.replay_episodes()
        if episodes and not self.replay_repo_id:
            raise ValueError("--strategy.replay_repo_id is required when a phase is replayed")
        unset = [f"--strategy.{name}_episode" for name, index in episodes.items() if index < 0]
        if unset:
            raise ValueError(f"Set {', '.join(unset)} (episode indices of the replay dataset)")


def choose_bin(verdict: str, z_score: float, heavy_bin: str) -> tuple[str, str]:
    """Bin for a weighing verdict; an UNSURE verdict goes by the sign of its z-score.

    Returns:
        (bin, decided_as) where decided_as is HEAVIER or LIGHTER.
    """
    decided = verdict if verdict in ("HEAVIER", "LIGHTER") else ("HEAVIER" if z_score > 0 else "LIGHTER")
    light_bin = BINS[1] if heavy_bin == BINS[0] else BINS[0]
    return (heavy_bin if decided == "HEAVIER" else light_bin), decided


def _git_commit() -> str:
    if os.environ.get("LEROBOT_GIT_COMMIT"):
        return os.environ["LEROBOT_GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


class WeightSortStrategy(BaseStrategy):
    """Pick (policy) -> weigh (program) -> place left/right (policy), one object per trial."""

    config: WeightSortStrategyConfig
    _classifier: Any = None  # WeightClassifier when --strategy.classifier_path is set
    _policy_stages = False  # the B1 checkpoint also outputs the stage one-hot (STAGE_NAMES)
    _flags: Any = None  # WeighFlagsObservationStep in the full-episode format

    TRIAL_FIELDS = [
        "trial", "wall_time", "label", "true_mass_g", "pick_ok", "pick_s", "weigh_attempts",
        "verdict", "z_score", "decided", "bin", "delta", "empty_ref_trial", "place_task", "pick_clip", "place_clip",
        "policy_strokes", "done_by", "cut_by", "policy_stages",
    ]

    def setup(self, ctx: RolloutContext) -> None:
        from lerobot.processor import make_default_processors
        from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context
        from lerobot.robots.so_follower.dynamics.torque_estimator_processor import (
            TorqueEstimatorProcessorStep,
            make_so_torque_pipeline_steps,
        )
        from lerobot.robots.so_follower.dynamics.weigh_routine import WeighRoutine, load_weigh_reference
        from lerobot.robots.so_follower.leader_alignment import load_pose_file

        cfg = self.config
        cfg.validate()
        robot = ctx.hardware.robot_wrapper
        robot_cfg = ctx.runtime.cfg.robot
        self._reference = load_weigh_reference(cfg.weigh_session_dir, cfg.classify_feature)
        pose = load_pose_file(self._reference.pose_file, robot_id=robot_cfg.id)
        self._weigh_pose = np.array([pose[f"{m}.pos"] for m in self._motors()], dtype=float)
        self._weigh_pose[5] = cfg.gripper_close_pos

        # Separate observation pipeline for weighing: the policy's own pipeline has no estimator.
        _, _, pipeline = make_default_processors()
        steps = make_so_torque_pipeline_steps(
            self._motors(), robot_cfg.type, robot_cfg.id, estimation_method="ekf", use_static_gate=False
        )
        pipeline.steps = list(pipeline.steps) + steps
        estimator = next(s for s in steps if isinstance(s, TorqueEstimatorProcessorStep))
        if not estimator._initialized or estimator.estimation_method != "ekf":
            raise RuntimeError("The torque estimator is not running the EKF; weighing would not match E033")
        self._weigh_pipeline = pipeline
        self._pin_ctx = build_pinocchio_context(robot_cfg.type)
        self._routine = WeighRoutine(robot, pipeline, self._pin_ctx, self._reference.routine)
        self._grasp = GraspDetector(cfg.holding_min_gripper_current, cfg.grasp_hold_s, cfg.lift_min_m)
        self._clips = self._load_clips()
        self._classifier = None
        if cfg.classifier_path:
            from lerobot.robots.so_follower.weight_classifier import WeightClassifier

            self._classifier = WeightClassifier.load(cfg.classifier_path)
            if cfg.weigh_by == "policy" and self._classifier.segmentation != "height":
                raise ValueError(
                    "--strategy.weigh_by=policy needs a classifier trained with --segmentation height "
                    f"({cfg.classifier_path} uses {self._classifier.segmentation!r})"
                )
        self._flags = None
        if cfg.episode_format == "full":
            from lerobot.robots.so_follower.weight_sort_episode import WeighFlagsObservationStep

            if getattr(ctx.runtime.cfg, "variant", "V0") != "V0":
                raise ValueError("--strategy.episode_format=full builds observation.state itself; use --variant=V0")
            self._flags = WeighFlagsObservationStep()
            pipeline_obs = ctx.processors.robot_observation_processor
            pipeline_obs.steps = list(pipeline_obs.steps) + [self._flags]

        self._out = Path(cfg.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self._out.mkdir(parents=True, exist_ok=False)
        (self._out / "config.json").write_text(json.dumps({
            "strategy": asdict(cfg),
            "policy_path": str(getattr(getattr(ctx.runtime.cfg, "policy", None), "pretrained_path", ""))
            if cfg.uses_policy
            else "",
            "replay_clips": {name: clip.source for name, clip in self._clips.items()},
            "weigh_reference": asdict(self._reference),
            "git_commit": _git_commit(),
        }, indent=2, default=str))
        self._empty_means: dict[str, float] | None = None
        self._empty_summary: dict[str, Any] | None = None  # weighing_summaries of the empty run
        self._empty_ref_trial = -1
        logger.info("Weight sorting: %d baseline runs from %s; output %s",
                    len(self._reference.baseline_deltas), cfg.weigh_session_dir, self._out)
        if self._reference.two_references:
            from lerobot.robots.so_follower.dynamics.weigh_routine import reference_separation

            sep = reference_separation(self._reference.baseline_deltas, self._reference.heavy_deltas)
            logger.info("Two references (light %d runs, heavy %d runs): light %+.3f N, heavy %+.3f N, "
                        "threshold %+.3f N, separation %.1f pooled sd -- sorted at the midpoint, no UNSURE",
                        len(self._reference.baseline_deltas), len(self._reference.heavy_deltas),
                        sep["light_mean"], sep["heavy_mean"], sep["threshold"], sep["separation_sd"])

        self._policy_stages = False
        if cfg.uses_policy:
            self._policy_stages = self._attach_stage_outputs(ctx)
            self._init_engine(ctx)

    @staticmethod
    def _attach_stage_outputs(ctx: RolloutContext) -> bool:
        """If the checkpoint's action is the six joint targets plus the stage one-hot, label the
        extra dims with ``STAGE_NAMES`` so ``send_next_action`` passes them through (the follower
        only takes ``.pos`` keys) and the strategy can read them. Returns whether it did."""
        from lerobot.robots.so_follower.weight_sort_episode import STAGE_NAMES

        policy_cfg = getattr(ctx.runtime.cfg, "policy", None)
        action_ft = (getattr(policy_cfg, "output_features", None) or {}).get("action")
        keys = ctx.data.ordered_action_keys
        if action_ft is None or action_ft.shape[0] != len(keys) + len(STAGE_NAMES):
            return False
        names = getattr(policy_cfg, "action_feature_names", None)
        if names and tuple(names[-len(STAGE_NAMES) :]) != STAGE_NAMES:
            raise ValueError(f"The checkpoint's extra action dims are {names[len(keys):]}, not {STAGE_NAMES}")
        keys.extend(STAGE_NAMES)
        logger.info("The policy outputs its stage (%d extra action dims)", len(STAGE_NAMES))
        return True

    def _load_clips(self) -> dict[str, Any]:
        from lerobot.robots.so_follower.trajectory_replay import load_replay_clip

        cfg = self.config
        expected = {"pick": cfg.pick_task, "place_left": cfg.place_left_task, "place_right": cfg.place_right_task}
        clips = {}
        for name, episode in cfg.replay_episodes().items():
            clip = load_replay_clip(cfg.replay_repo_id, cfg.replay_root, episode)
            # pick_0, pick_1, ... are pick clips; place_left_0, place_left_1, ... are left place clips
            phase = next(p for p in ("pick", "place_left", "place_right") if name.startswith(p))
            if expected[phase] not in clip.task:
                raise ValueError(f"{clip.source} has task {clip.task!r}, expected {expected[phase]!r} for {name}")
            clips[name] = clip
        return clips

    @staticmethod
    def _motors() -> list[str]:
        from lerobot.robots.so_follower.leader_alignment import SO_MOTORS

        return SO_MOTORS

    # ------------------------------------------------------------------ policy phases

    def _tcp_z(self, obs: dict[str, Any]) -> float:
        from lerobot.robots.so_follower.dynamics.weigh_routine import tcp_jacobian_z

        q = np.array([float(obs[f"{m}.pos"]) for m in self._motors()])
        return float(tcp_jacobian_z(q, self._pin_ctx)[0][2])

    def _run_policy(self, ctx: RolloutContext, timer: CycleTimer, task: str, timeout_s: float,
                    detect_grasp: bool) -> tuple[bool, float]:
        """Drive the robot with the policy under ``task``; returns (grasp detected, seconds)."""
        engine = self._require_engine()
        robot = ctx.hardware.robot_wrapper
        interpolator = self._require_interpolator()
        cfg = ctx.runtime.cfg

        self.reset_control_state()  # drop actions queued under the previous instruction
        engine.set_task(task)
        timer.restart()
        engine.resume()
        start = time.perf_counter()
        if detect_grasp:
            self._grasp.reset()
        grasped = False
        try:
            while not ctx.runtime.shutdown_event.is_set():
                self._tick(timer, new_cycle=interpolator.needs_new_action())
                elapsed = time.perf_counter() - start
                if elapsed >= timeout_s:
                    break
                obs = robot.get_observation()
                obs_processed = self._process_observation_and_notify(ctx.processors, obs)
                if self._handle_warmup(cfg.use_torch_compile, timer):
                    continue
                send_next_action(obs_processed, obs, ctx, interpolator, timer)
                if detect_grasp and self._grasp.update(elapsed, float(obs["gripper.current_raw"]), self._tcp_z(obs)):
                    grasped = True
                    break
                timer.wait()
        finally:
            engine.pause()
            self.hold_control_state(ctx.hardware)
        return grasped, time.perf_counter() - start

    def _play(self, ctx: RolloutContext, name: str) -> None:
        """Replay a clip, starting from the servo goals so a held object stays squeezed."""
        from lerobot.robots.so_follower.leader_alignment import read_goal_positions
        from lerobot.robots.so_follower.trajectory_replay import play_clip

        robot = ctx.hardware.robot_wrapper
        play_clip(
            robot,
            self._clips[name],
            approach_speed_deg_s=self.config.replay_approach_speed_deg_s,
            start=read_goal_positions(robot),
            should_stop=ctx.runtime.shutdown_event.is_set,
        )

    def _pick(self, ctx: RolloutContext, timer: CycleTimer | None, trial: int = 0) -> tuple[bool, float]:
        """Pick phase; returns (grasped and lifted, seconds). Replay uses the trial's pick clip."""
        cfg = self.config
        if cfg.pick_source == "policy":
            assert timer is not None
            task = cfg.full_task if cfg.episode_format == "full" else cfg.pick_task
            return self._run_policy(ctx, timer, task, cfg.pick_timeout_s, detect_grasp=True)
        robot = ctx.hardware.robot_wrapper
        start = time.perf_counter()
        z0 = self._tcp_z(robot.get_observation())
        self._play(ctx, cfg.pick_clip_name(trial))
        # Judge over ~0.3 s, not one reading: the current of a gripper holding a box dips to 0 now and
        # then (recorded picks: 0.0 within the last second while holding), which failed good picks.
        from lerobot.utils.robot_utils import precise_sleep

        currents, heights = [], []
        for _ in range(9):
            obs = robot.get_observation()
            currents.append(float(obs["gripper.current_raw"]))
            heights.append(self._tcp_z(obs) - z0)
            precise_sleep(1 / 30)
        current, lift = float(np.median(currents)), float(np.median(heights))
        lifted = lift >= cfg.lift_min_m
        squeezing = current > cfg.holding_min_gripper_current
        logger.info("Replayed pick: gripper current %.1f (need > %g)%s, lift %.1f cm (need %.1f)%s",
                    current, cfg.holding_min_gripper_current, "" if squeezing else " FAIL",
                    lift * 100, cfg.lift_min_m * 100, "" if lifted else " FAIL")
        return lifted and squeezing, time.perf_counter() - start

    def _place(self, ctx: RolloutContext, timer: CycleTimer | None, bin_name: str) -> str:
        """Place phase; returns the replayed clip's source ("" for the policy)."""
        cfg = self.config
        if cfg.place_source == "policy":
            assert timer is not None
            self._run_policy(ctx, timer, self._place_task(bin_name), cfg.place_duration_s, detect_grasp=False)
            return ""
        name = cfg.place_clip_name(bin_name, self._placed[bin_name])
        self._play(ctx, name)
        self._placed[bin_name] += 1
        return self._clips[name].source

    def _bin_full(self, bin_name: str) -> bool:
        """True when the bin's per-bin place list is used up (no clip for one more box)."""
        listed = self.config.place_episodes(bin_name)
        return self.config.place_source == "replay" and bool(listed) and self._placed[bin_name] >= len(listed)

    def _place_task(self, bin_name: str) -> str:
        cfg = self.config
        if cfg.episode_format == "full":
            return cfg.full_task
        return cfg.place_left_task if bin_name == "left" else cfg.place_right_task

    # ------------------------------------------------------------------ program phases

    def set_weigh_observer(self, observer: Any) -> None:
        """Call ``observer`` with every estimator-processed observation of the weighings (after
        setup()), e.g. to show the forces in Rerun."""
        self._routine.observer = observer

    def _weigh_once(self, keep_grip: bool = False) -> Any:
        """Move to the weigh pose and weigh; returns the ``WeighRunResult``.

        ``keep_grip`` keeps the gripper target the policy left (the full-episode recordings keep
        the operator's grip); otherwise the gripper closes to ``gripper_close_pos`` (E033).
        """
        from lerobot.robots.so_follower.leader_alignment import read_goal_positions

        self._weigh_pipeline.reset()  # the estimator was not fed during the policy phase
        # Start from the last commanded goal, not the measured pose: the gap is what holds the arm up
        # and squeezes the object. The gripper goes straight to its target (never looser).
        start = read_goal_positions(self._routine.robot)
        bottom = self._weigh_pose.copy()
        if keep_grip:
            bottom[5] = float(start["gripper.pos"])
        self._routine.approach(bottom, start=start, gripper_immediate=True)  # elbow from above
        return self._routine.run(bottom)

    def _save_weighing(self, kind: str, result: Any) -> None:
        """Keep one weighing for diagnosis: a row in ``weighings.csv`` (stroke means, gripper current,
        TCP height) and its per-frame / per-stroke CSVs under ``weighings/<n>_trial<t>_<kind>/``."""
        n = getattr(self, "_n_weighings", 0)
        self._n_weighings = n + 1
        trial = getattr(self, "_trial", -1)
        name = f"{n:03d}_trial{trial}_{kind}"
        frames = {k: np.asarray(v) for k, v in getattr(result, "frames", {}).items()}
        strokes = list(getattr(result, "strokes", []))
        if frames or strokes:
            run_dir = self._out / "weighings" / name
            run_dir.mkdir(parents=True, exist_ok=True)
            if frames:
                with open(run_dir / "frames.csv", "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(list(frames))
                    writer.writerows(zip(*[frames[k].tolist() for k in frames], strict=True))
            if strokes:
                with open(run_dir / "strokes.csv", "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(strokes[0]))
                    writer.writeheader()
                    writer.writerows(strokes)

        def frame_mean(key: str) -> float | str:
            return round(float(np.mean(frames[key])), 3) if key in frames and len(frames[key]) else ""

        row = {"weighing": name, "trial": trial, "kind": kind,
               **{k: round(float(v), 4) for k, v in result.means.items()},
               "gripper_current_mean": frame_mean("gripper_current_raw"), "tcp_z_mean": frame_mean("tcp_z")}
        path = self._out / "weighings.csv"
        new_file = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    def _measure_empty(self, ctx: RolloutContext, trial: int) -> None:
        from lerobot.robots.so_follower.weight_sort_episode import weighing_summaries

        if self.config.auto:
            logger.info("Weighing the empty gripper for the empty reference (auto mode, no prompt)")
        else:
            input("Gripper must be EMPTY for the empty reference. Press Enter to measure it... ")
        result = self._weigh_once()
        self._save_weighing("empty", result)
        self._empty_means = result.means
        if self._classifier is not None:  # the classifier may use the strokes cut by height
            self._empty_summary = weighing_summaries(result.frames, self._routine.cfg)
        self._empty_ref_trial = trial
        logger.info("Empty reference: %s", {k: round(v, 3) for k, v in self._empty_means.items()})
        self.return_to_initial_position(ctx.hardware)

    def _classify(self) -> tuple[Any, float, int]:
        """Weigh the held object; returns (Verdict, delta N, attempts).

        With two references (light ``baseline`` + ``heavy_ref``) the verdict is never UNSURE, so one
        weighing suffices; with one baseline an UNSURE verdict is re-weighed up to max_weigh_attempts.
        """
        assert self._empty_means is not None
        keep_grip = self.config.keep_grip_while_weighing
        if self._classifier is not None:
            from lerobot.robots.so_follower.dynamics.weigh_routine import Verdict
            from lerobot.robots.so_follower.weight_classifier import SEGMENTATION_KEYS
            from lerobot.robots.so_follower.weight_sort_episode import weighing_summaries

            result = self._weigh_once(keep_grip)
            summary = weighing_summaries(result.frames, self._routine.cfg)
            means_key, strokes_key = SEGMENTATION_KEYS[self._classifier.segmentation]
            p_heavy = self._p_heavy(summary[means_key], summary[strokes_key])
            label = "HEAVIER" if p_heavy >= 0.5 else "LIGHTER"
            return Verdict(label, _log_odds(p_heavy)), p_heavy, 1
        mean_key = self._reference.feature_key.removeprefix("delta_")
        verdict, delta = None, float("nan")
        for attempt in range(1, self.config.max_weigh_attempts + 1):
            result = self._weigh_once(keep_grip)
            self._save_weighing("object", result)
            means = result.means
            delta = means[mean_key] - self._empty_means[mean_key]
            verdict = self._reference.classify(delta, self.config.n_sigma)
            logger.info("Weighing %d: %s %+.3f N -> %s (%+.1f sd)", attempt, mean_key, delta, verdict.label,
                        verdict.z_score)
            if verdict.label != "UNSURE":
                return verdict, delta, attempt
        return verdict, delta, self.config.max_weigh_attempts

    def _p_heavy(self, means: dict[str, float], strokes: list[dict[str, Any]]) -> float:
        """Classifier P(heavy) for one weighing, referenced to the empty run cut the same way."""
        from lerobot.robots.so_follower.weight_classifier import (
            SEGMENTATION_KEYS,
            delta_features,
            weighing_values,
        )

        assert self._empty_summary is not None
        empty = self._empty_summary[SEGMENTATION_KEYS[self._classifier.segmentation][0]]
        x = delta_features(weighing_values(means, strokes), empty, self._classifier.feature_names)
        p_heavy = float(self._classifier.probability(x)[0])
        logger.info("Classifier: P(heavy) = %.3f", p_heavy)
        return p_heavy

    def _policy_weighed_episode(self, ctx: RolloutContext, timer: CycleTimer, row: dict[str, Any]) -> None:
        """One B1 episode where the policy also weighs (one stroke); the program only watches.

        The policy runs under ``full_task`` with (weighed, is_heavy) = (0, 0). After the grasp and
        lift the torque-estimator pipeline is fed every tick; once the TCP has gone up and back down
        at the weigh pose, the stroke is cut by height, classified, and the flags become
        (1, is_heavy) for the rest of the episode (the place).
        """
        from lerobot.robots.so_follower.dynamics.weigh_routine import (
            STROKE_JOINTS,
            run_means,
            tcp_jacobian_z,
            vertical_force_from_joints,
        )
        from lerobot.robots.so_follower.weight_sort_episode import PolicyWeighMonitor

        cfg = self.config
        engine = self._require_engine()
        robot = ctx.hardware.robot_wrapper
        interpolator = self._require_interpolator()
        monitor = PolicyWeighMonitor(
            self._weigh_pose,
            ctx.runtime.cfg.fps,
            cfg.holding_min_gripper_current,
            cfg.grasp_hold_s,
            cfg.lift_min_m,
            timeout_s=cfg.policy_weigh_timeout_s,
            use_stages=self._policy_stages,
        )
        stage = None
        stages_seen: list[str] = []
        joints = [self._motors().index(j) for j in STROKE_JOINTS]
        assert self._flags is not None
        self._flags.set(weighed=False, is_heavy=False)
        self.reset_control_state()
        engine.set_task(cfg.full_task)
        timer.restart()
        engine.resume()
        start = time.perf_counter()
        phase, done_at = monitor.phase, None
        try:
            while not ctx.runtime.shutdown_event.is_set():
                self._tick(timer, new_cycle=interpolator.needs_new_action())
                elapsed = time.perf_counter() - start
                if elapsed >= cfg.policy_episode_timeout_s:
                    break
                if done_at is not None and elapsed - done_at >= cfg.place_duration_s:
                    break
                obs = robot.get_observation()
                obs_processed = self._process_observation_and_notify(ctx.processors, obs)
                if self._handle_warmup(ctx.runtime.cfg.use_torch_compile, timer):
                    continue
                sent = send_next_action(obs_processed, obs, ctx, interpolator, timer)
                if self._policy_stages and sent is not None:
                    stage = _stage_from_action(sent[TransitionKey.ACTION])
                    if not stages_seen or stages_seen[-1] != stage:
                        stages_seen.append(stage)
                        logger.info("Policy stage: %s (%.1f s)", stage, elapsed)
                q = np.array([float(obs[f"{m}.pos"]) for m in self._motors()])
                pos, jac = tcp_jacobian_z(q, self._pin_ctx)
                forces = {}
                if phase in ("approach", "weigh"):  # feed the estimator from the lift on
                    est = self._weigh_pipeline(obs)
                    tau = np.array([float(est[f"{j}.estimated/tau_ext"]) for j in STROKE_JOINTS])
                    forces = {"fz": float(est["tcp/wrench/fz"]),
                              "fz_slef": vertical_force_from_joints(tau, jac[2, joints])}
                previous = phase
                phase = monitor.update(
                    elapsed, q, float(obs["gripper.current_raw"]), float(pos[2]), forces, stage
                )
                if previous == "pick" and phase == "approach":
                    self._weigh_pipeline.reset()
                    row.update(pick_ok=1, pick_s=round(elapsed, 2))
                if phase == "failed":
                    logger.warning(
                        "No complete stroke within %.0f s at the weigh pose", cfg.policy_weigh_timeout_s
                    )
                    break
                if phase == "done" and done_at is None:
                    done_at = elapsed
                    strokes = monitor.strokes(self._routine.cfg)
                    p_heavy = self._p_heavy(run_means(strokes), strokes)
                    decided = "HEAVIER" if p_heavy >= 0.5 else "LIGHTER"
                    bin_name, decided = choose_bin(decided, _log_odds(p_heavy), cfg.heavy_bin)
                    self._flags.set(weighed=True, is_heavy=decided == "HEAVIER")
                    row.update(
                        weigh_attempts=1,
                        verdict=decided,
                        z_score=round(_log_odds(p_heavy), 2),
                        decided=decided,
                        bin=bin_name,
                        delta=round(p_heavy, 4),
                        place_task=cfg.full_task,
                        policy_strokes=len({r["stroke"] for r in strokes}),
                        done_by=monitor.done_by,
                        cut_by=monitor.cut_by,
                    )
                    logger.info(
                        "Policy stroke done (%s, cut by %s): %s -> %s bin",
                        monitor.done_by,
                        monitor.cut_by,
                        decided,
                        bin_name,
                    )
                timer.wait()
        finally:
            engine.pause()
            self.hold_control_state(ctx.hardware)
        row.setdefault("pick_ok", 0)
        if stages_seen:
            row["policy_stages"] = " ".join(stages_seen)

    def _squeezing(self, ctx: RolloutContext) -> bool:
        """Still holding the object: median gripper current over ~0.3 s (single readings dip to 0)."""
        from lerobot.utils.robot_utils import precise_sleep

        currents = []
        for _ in range(9):
            currents.append(float(ctx.hardware.robot_wrapper.get_observation()["gripper.current_raw"]))
            precise_sleep(1 / 30)
        current = float(np.median(currents))
        if current <= self.config.holding_min_gripper_current:
            logger.info("Grip check before weighing: gripper current %.1f (need > %g)", current,
                        self.config.holding_min_gripper_current)
        return current > self.config.holding_min_gripper_current

    # ------------------------------------------------------------------ main loop

    def run(self, ctx: RolloutContext) -> None:
        cfg = self.config
        timer = None
        if cfg.uses_policy:
            timer = CycleTimer(ctx.runtime.cfg.fps, self._require_interpolator().multiplier, records_data=False,
                               report=ctx.runtime.cadence_report)
        trials_csv = self._out / "trials.csv"
        trial = 0
        self._placed = dict.fromkeys(BINS, 0)  # boxes put into each bin during this run
        try:
            while not ctx.runtime.shutdown_event.is_set():
                if cfg.n_trials and trial >= cfg.n_trials:
                    break
                self._trial = trial  # labels the weighings saved during this trial
                n_picks = len(cfg.pick_episodes) if cfg.pick_source == "replay" else 0
                if n_picks and trial >= n_picks:
                    logger.info("All %d pick episodes used (%s); stopping", n_picks, cfg.pick_episodes)
                    break
                if self._empty_means is None or trial - self._empty_ref_trial >= cfg.empty_reference_every:
                    self._measure_empty(ctx, trial)
                pick_clip = self._clips[cfg.pick_clip_name(trial)].source if cfg.pick_source == "replay" else ""
                where = (f"pick {trial + 1}/{n_picks} replays {pick_clip}" if n_picks
                         else "Put ONE object on the table")
                listed_mass = cfg.true_masses_g[trial] if trial < len(cfg.true_masses_g) else None
                if cfg.auto:
                    answer = f"{listed_mass:g}" if listed_mass is not None else ""
                    logger.info("[trial %d] %s%s", trial, where,
                                f" (true mass {answer} g)" if answer else "")
                else:
                    answer = input(f"[trial {trial}] {where}. Enter its label or mass in g "
                                   "(optional), Enter to start, q to quit: ").strip()
                    if answer.lower() == "q":
                        break
                    if not answer and listed_mass is not None:
                        answer = f"{listed_mass:g}"
                row: dict[str, Any] = {"trial": trial, "wall_time": datetime.now().isoformat(timespec="seconds"),
                                       "label": answer, "empty_ref_trial": self._empty_ref_trial,
                                       "pick_clip": pick_clip}
                try:
                    row["true_mass_g"] = float(answer)
                except ValueError:
                    row["true_mass_g"] = ""

                if cfg.weigh_by == "policy":
                    assert timer is not None
                    self._policy_weighed_episode(ctx, timer, row)
                    self._finish_trial(ctx, trials_csv, row)
                    trial += 1
                    continue
                if self._flags is not None:
                    self._flags.set(weighed=False, is_heavy=False)
                grasped, pick_s = self._pick(ctx, timer, trial)
                row.update(pick_ok=int(grasped), pick_s=round(pick_s, 2))
                if not grasped:
                    logger.warning("Pick failed (no grasp + lift within %.0f s)", cfg.pick_timeout_s)
                elif not self._squeezing(ctx):
                    logger.warning("Grasp lost before weighing")
                    row["pick_ok"] = 0
                else:
                    verdict, delta, attempts = self._classify()
                    bin_name, decided = choose_bin(verdict.label, verdict.z_score, cfg.heavy_bin)
                    task = self._place_task(bin_name)
                    row.update(weigh_attempts=attempts, verdict=verdict.label, z_score=round(verdict.z_score, 2),
                               decided=decided, bin=bin_name, delta=round(delta, 4), place_task=task)
                    logger.info("Trial %d: %s -> %s bin", trial, decided, bin_name)
                    if self._flags is not None:
                        self._flags.set(weighed=True, is_heavy=decided == "HEAVIER")
                    if self._bin_full(bin_name):
                        logger.error("The %s bin already holds %d boxes (no place clip for another); stopping. "
                                     "Take the held box out by hand.", bin_name, self._placed[bin_name])
                        row["place_clip"] = "bin full"
                        self._finish_trial(ctx, trials_csv, row)
                        break
                    row["place_clip"] = self._place(ctx, timer, bin_name)

                self._finish_trial(ctx, trials_csv, row)
                trial += 1
        finally:
            if timer is not None:
                timer.log_run_summary()
            logger.info("Weight sorting ended after %d trials; results in %s", trial, trials_csv)

    def _finish_trial(self, ctx: RolloutContext, trials_csv: Path, row: dict[str, Any]) -> None:
        self.return_to_initial_position(ctx.hardware)
        new_file = not trials_csv.exists()
        with open(trials_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.TRIAL_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in self.TRIAL_FIELDS})


def _log_odds(p: float) -> float:
    """log(p / (1 - p)); carried in the z_score column so choose_bin and trials.csv keep working."""
    return float(np.log(max(p, 1e-9) / max(1 - p, 1e-9)))


def _stage_from_action(action: dict[str, float]) -> str:
    """The stage whose one-hot output is largest (``STAGE_NAMES`` entries of the action dict)."""
    from lerobot.robots.so_follower.weight_sort_episode import STAGE_NAMES, STAGES

    return STAGES[int(np.argmax([float(action[name]) for name in STAGE_NAMES]))]
