"""Weight-sorting rollout: the policy picks, a scripted routine weighs, the policy places.

One trial (docs/project/TODO_weight_sorting.md, docs/project/THOR_TODO.md section 10):

1. Policy, instruction ``pick_task``. Ends when the gripper squeezes something
   (``gripper.current_raw`` above a threshold) for ``grasp_hold_s`` and the TCP has risen
   ``lift_min_m`` above where the trial started; fails after ``pick_timeout_s``.
2. Program: inference is paused and the policy's queued actions are dropped; the arm moves to
   the weighing pose and runs the weighing motion of ``scripts/hpi_weigh_routine.py``; the
   reading is compared with the baseline item of a weighing session (HEAVIER / LIGHTER).
3. Policy, instruction ``place_left_task`` or ``place_right_task`` for ``place_duration_s``,
   starting from the weighing pose, as in the recorded place demonstrations.
4. Program: back to the initial position; wait for the next object.

An empty-gripper reference is weighed at the start and every ``empty_reference_every`` trials,
because the reading drifts between sessions (E032).

Run through ``scripts/hpi_sort_by_weight.py``, which registers ``--strategy.type=weight_sort``
and then runs ``lerobot-rollout``.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.utils.cycle_timer import CycleTimer

from ..configs import RolloutStrategyConfig
from ..context import RolloutContext
from .base import BaseStrategy
from .core import send_next_action

logger = logging.getLogger(__name__)

BINS = ("left", "right")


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

    pick_task: str = "Pick up the object"
    place_left_task: str = "Place the object in the left bin"
    place_right_task: str = "Place the object in the right bin"
    pick_timeout_s: float = 30.0
    grasp_hold_s: float = 0.5
    lift_min_m: float = 0.03
    place_duration_s: float = 15.0

    n_trials: int = 0  # 0 = until "q" at the prompt
    output_dir: str = "outputs/weight_sort"

    def validate(self) -> None:
        """Checked in setup() rather than __post_init__, so draccus can build a default instance."""
        if not self.weigh_session_dir:
            raise ValueError("--strategy.weigh_session_dir is required (a hpi_weigh_routine.py session)")
        if self.heavy_bin not in BINS:
            raise ValueError(f"--strategy.heavy_bin must be one of {BINS}")
        if self.max_weigh_attempts < 1:
            raise ValueError("--strategy.max_weigh_attempts must be >= 1")


class GraspDetector:
    """Decides that the policy has picked the object up.

    Grasped = the gripper squeezes (current above ``min_current``) continuously for ``hold_s``
    seconds while the TCP is at least ``lift_min_m`` above its height at :meth:`reset`.
    """

    def __init__(self, min_current: float, hold_s: float, lift_min_m: float):
        self.min_current = min_current
        self.hold_s = hold_s
        self.lift_min_m = lift_min_m
        self._z0: float | None = None
        self._since: float | None = None

    def reset(self, tcp_z0: float) -> None:
        self._z0 = tcp_z0
        self._since = None

    def update(self, t: float, gripper_current: float, tcp_z: float) -> bool:
        """Feed one sample (time s, raw gripper current, TCP height m); True once grasped."""
        if self._z0 is None:
            raise RuntimeError("GraspDetector.reset() must be called first")
        if gripper_current <= self.min_current or tcp_z - self._z0 < self.lift_min_m:
            self._since = None
            return False
        self._since = t if self._since is None else self._since
        return t - self._since >= self.hold_s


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

    TRIAL_FIELDS = [
        "trial", "wall_time", "label", "true_mass_g", "pick_ok", "pick_s", "weigh_attempts",
        "verdict", "z_score", "decided", "bin", "delta", "empty_ref_trial", "place_task",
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

        self._out = Path(cfg.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self._out.mkdir(parents=True, exist_ok=False)
        (self._out / "config.json").write_text(json.dumps({
            "strategy": asdict(cfg),
            "policy_path": str(getattr(ctx.runtime.cfg.policy, "pretrained_path", "")),
            "weigh_reference": asdict(self._reference),
            "git_commit": _git_commit(),
        }, indent=2, default=str))
        self._empty_means: dict[str, float] | None = None
        self._empty_ref_trial = -1
        logger.info("Weight sorting: %d baseline runs from %s; output %s",
                    len(self._reference.baseline_deltas), cfg.weigh_session_dir, self._out)

        self._init_engine(ctx)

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
            self._grasp.reset(self._tcp_z(robot.get_observation()))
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

    # ------------------------------------------------------------------ program phases

    def _weigh_once(self) -> dict[str, float]:
        from lerobot.robots.so_follower.leader_alignment import read_goal_positions

        self._weigh_pipeline.reset()  # the estimator was not fed during the policy phase
        # Start from the last commanded goal, not the measured pose: the gap is what holds the arm up
        # and squeezes the object. The gripper goes straight to the closing target (never looser).
        start = read_goal_positions(self._routine.robot)
        self._routine.move_to(self._weigh_pose, start=start, gripper_immediate=True)
        return self._routine.run(self._weigh_pose).means

    def _measure_empty(self, ctx: RolloutContext, trial: int) -> None:
        input("Gripper must be EMPTY for the empty reference. Press Enter to measure it... ")
        self._empty_means = self._weigh_once()
        self._empty_ref_trial = trial
        logger.info("Empty reference: %s", {k: round(v, 3) for k, v in self._empty_means.items()})
        self.return_to_initial_position(ctx.hardware)

    def _classify(self) -> tuple[Any, float, int]:
        """Weigh the held object; returns (Verdict, delta N, attempts)."""
        from lerobot.robots.so_follower.dynamics.weigh_routine import classify_against_baseline

        assert self._empty_means is not None
        mean_key = self._reference.feature_key.removeprefix("delta_")
        verdict, delta = None, float("nan")
        for attempt in range(1, self.config.max_weigh_attempts + 1):
            means = self._weigh_once()
            delta = means[mean_key] - self._empty_means[mean_key]
            verdict = classify_against_baseline(delta, self._reference.baseline_deltas, self.config.n_sigma)
            logger.info("Weighing %d: %s %+.3f N -> %s (%+.1f sd)", attempt, mean_key, delta, verdict.label,
                        verdict.z_score)
            if verdict.label != "UNSURE":
                return verdict, delta, attempt
        return verdict, delta, self.config.max_weigh_attempts

    def _squeezing(self, ctx: RolloutContext) -> bool:
        obs = ctx.hardware.robot_wrapper.get_observation()
        return float(obs["gripper.current_raw"]) > self.config.holding_min_gripper_current

    # ------------------------------------------------------------------ main loop

    def run(self, ctx: RolloutContext) -> None:
        cfg = self.config
        interpolator = self._require_interpolator()
        timer = CycleTimer(ctx.runtime.cfg.fps, interpolator.multiplier, records_data=False,
                           report=ctx.runtime.cadence_report)
        trials_csv = self._out / "trials.csv"
        trial = 0
        try:
            while not ctx.runtime.shutdown_event.is_set():
                if cfg.n_trials and trial >= cfg.n_trials:
                    break
                if self._empty_means is None or trial - self._empty_ref_trial >= cfg.empty_reference_every:
                    self._measure_empty(ctx, trial)
                answer = input(f"[trial {trial}] Put ONE object on the table. Enter its label or mass in g "
                               "(optional), Enter to start, q to quit: ").strip()
                if answer.lower() == "q":
                    break
                row: dict[str, Any] = {"trial": trial, "wall_time": datetime.now().isoformat(timespec="seconds"),
                                       "label": answer, "empty_ref_trial": self._empty_ref_trial}
                try:
                    row["true_mass_g"] = float(answer)
                except ValueError:
                    row["true_mass_g"] = ""

                grasped, pick_s = self._run_policy(ctx, timer, cfg.pick_task, cfg.pick_timeout_s, detect_grasp=True)
                row.update(pick_ok=int(grasped), pick_s=round(pick_s, 2))
                if not grasped:
                    logger.warning("Pick failed (no grasp + lift within %.0f s)", cfg.pick_timeout_s)
                elif not self._squeezing(ctx):
                    logger.warning("Grasp lost before weighing")
                    row["pick_ok"] = 0
                else:
                    verdict, delta, attempts = self._classify()
                    bin_name, decided = choose_bin(verdict.label, verdict.z_score, cfg.heavy_bin)
                    task = cfg.place_left_task if bin_name == "left" else cfg.place_right_task
                    row.update(weigh_attempts=attempts, verdict=verdict.label, z_score=round(verdict.z_score, 2),
                               decided=decided, bin=bin_name, delta=round(delta, 4), place_task=task)
                    logger.info("Trial %d: %s -> %s bin", trial, decided, bin_name)
                    self._run_policy(ctx, timer, task, cfg.place_duration_s, detect_grasp=False)

                self.return_to_initial_position(ctx.hardware)
                new_file = not trials_csv.exists()
                with open(trials_csv, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=self.TRIAL_FIELDS)
                    if new_file:
                        writer.writeheader()
                    writer.writerow({k: row.get(k, "") for k in self.TRIAL_FIELDS})
                trial += 1
        finally:
            timer.log_run_summary()
            logger.info("Weight sorting ended after %d trials; results in %s", trial, trials_csv)
