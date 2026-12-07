"""One weight-sorting episode per box: teleoperated pick, scripted weighing, teleoperated place.

Used by ``lerobot-record --weight_sort.pose_file=...`` (docs/project/REAL_DATA_COLLECTION.md) and,
for the grasp check and the B1 state flags, by the ``weight_sort`` rollout strategy.

Recorded episode (task "Sort the object by weight"), same segments as the sim's full episodes
(``sim/scripts/generate_demos.py``):

  pick      teleop, until the gripper squeezes and the TCP is ``lift_min_m`` above its height at
            the start of the squeeze, held for ``grasp_hold_s`` (:class:`GraspDetector`)
  to_weigh  program: straight joint-space move to the weigh pose at ``approach_speed_deg_s``
  weigh     program: the E033 weighing strokes (``weigh_routine.build_stroke_trajectory``)
  place     teleop, from the weigh pose, until the operator ends the episode

Between ``weigh`` and ``place`` the follower holds the weigh pose until the leader matches it
(``leader_alignment``); those frames are not recorded. The segment frame ranges, the box mass and
the per-stroke force means are written to ``weight_sort_episodes.jsonl`` next to the dataset, so
the full episodes can be split into pick / place episodes and the weight classifier can be
trained from the same recordings.

Positions use the robot's units: degrees for the arm joints, 0-100 for the gripper.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import ObservationProcessorStep, RobotObservation

from .dynamics.weigh_routine import (
    FEATURES,
    STROKE_JOINTS,
    WeighRoutineConfig,
    build_stroke_trajectory,
    run_means,
    summarize_strokes,
    vertical_force_from_joints,
)
from .leader_alignment import SO_MOTORS, alignment_status

logger = logging.getLogger(__name__)

FULL_TASK = "Sort the object by weight"
PICK_TASK = "Pick up the object"
PLACE_TASKS = {"left": "Place the object in the left bin", "right": "Place the object in the right bin"}
EPISODES_FILE = "weight_sort_episodes.jsonl"
FLAG_NAMES = ("weighed", "is_heavy")

PICK, TO_WEIGH, WEIGH, ALIGN, PLACE = "pick", "to_weigh", "weigh", "align", "place"


class GraspDetector:
    """Decides that the object has been picked up.

    Grasped = the gripper squeezes (current above ``min_current``) continuously for ``hold_s``
    seconds while the TCP is at least ``lift_min_m`` above its height when the squeeze started.
    The recording and the rollout use the same rule, so the recorded pick ends where the
    deployed pick hands over to the weighing.
    """

    def __init__(self, min_current: float, hold_s: float, lift_min_m: float):
        self.min_current = min_current
        self.hold_s = hold_s
        self.lift_min_m = lift_min_m
        self._ready = False
        self._z_grasp: float | None = None
        self._since: float | None = None

    def reset(self) -> None:
        self._ready = True
        self._z_grasp = None
        self._since = None

    def update(self, t: float, gripper_current: float, tcp_z: float) -> bool:
        """Feed one sample (time s, raw gripper current, TCP height m); True once grasped."""
        if not self._ready:
            raise RuntimeError("GraspDetector.reset() must be called first")
        if gripper_current <= self.min_current:
            self._z_grasp = None  # squeeze lost: the next squeeze is a new grasp
            self._since = None
            return False
        if self._z_grasp is None:
            self._z_grasp = tcp_z
        if tcp_z - self._z_grasp < self.lift_min_m:
            self._since = None
            return False
        self._since = t if self._since is None else self._since
        return t - self._since >= self.hold_s


def linear_joint_path(start: np.ndarray, goal: np.ndarray, speed_deg_s: float, fps: float) -> np.ndarray:
    """Per-frame targets (N, 6) from ``start`` to ``goal`` (deg; gripper excluded from the speed).

    The arm joint that travels furthest sets the duration; the last row equals ``goal``.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    distance = float(np.max(np.abs(goal[:5] - start[:5])))
    n = max(1, int(np.ceil(distance / speed_deg_s * fps)))
    return np.asarray([start + s * (goal - start) for s in np.linspace(0.0, 1.0, n + 1)[1:]])


def bin_for(mass_g: float, masses_g: tuple[float, float], heavy_bin: str) -> tuple[bool, str]:
    """(is_heavy, bin) of a box; ``masses_g`` = (light, heavy)."""
    if mass_g not in masses_g:
        raise ValueError(f"Mass {mass_g} g is not one of {masses_g}")
    is_heavy = mass_g == max(masses_g)
    light_bin = "left" if heavy_bin == "right" else "right"
    return is_heavy, heavy_bin if is_heavy else light_bin


@dataclass
class ControlStep:
    """What the record loop does this tick.

    mode: ``teleop`` (leader drives, frame recorded), ``script`` (send and record ``action``),
    or ``pause`` (send ``action`` to hold the arm, frame not recorded, episode clock stopped).
    """

    mode: str
    action: dict[str, float] | None = None


def _as_action(q: np.ndarray) -> dict[str, float]:
    return {f"{m}.pos": float(v) for m, v in zip(SO_MOTORS, q, strict=True)}


def _positions(values: dict[str, Any]) -> np.ndarray:
    return np.array([float(values[f"{m}.pos"]) for m in SO_MOTORS], dtype=float)


@dataclass
class FullEpisodeController:
    """Phase logic of one recorded weight-sorting episode (no hardware access).

    The record loop calls :meth:`step` once per tick with the fresh observation and the
    leader's action, before sending anything. ``tcp_z`` maps joint positions (6,) deg to the TCP
    height (m); ``stroke_top`` maps the weigh pose (6,) deg to the top of a stroke
    (``weigh_routine.solve_stroke_top``). Both are passed in so the logic runs without Pinocchio.
    """

    weigh_pose: np.ndarray  # (6,) deg; the gripper entry is replaced by the held gripper target
    tcp_z: Callable[[np.ndarray], float]
    stroke_top: Callable[[np.ndarray], np.ndarray]
    weigh: WeighRoutineConfig = field(default_factory=WeighRoutineConfig)
    min_gripper_current: float = 10.0
    grasp_hold_s: float = 0.5
    lift_min_m: float = 0.08
    align_tol_deg: float = 3.0
    align_gripper_tol: float = 2.0
    align_hold_s: float = 1.0
    report: Callable[[str], None] = print

    def __post_init__(self) -> None:
        self.weigh_pose = np.asarray(self.weigh_pose, dtype=float)
        self._detector = GraspDetector(self.min_gripper_current, self.grasp_hold_s, self.lift_min_m)
        self.phase: str | None = None

    def start_episode(self) -> None:
        self.phase = PICK
        self._detector.reset()
        self._frames = 0  # recorded frames so far
        self._bounds: dict[str, int] = {}
        self._queue: list[tuple[np.ndarray, str, int]] = []  # (target, weigh phase, stroke)
        self._hold: np.ndarray | None = None
        self._sent: tuple[str, int] | None = None  # weigh phase / stroke of the last sent target
        self._log: dict[str, list] = {"phase": [], "stroke": [], **{f: [] for f in FEATURES}}
        self._aligned_since: float | None = None

    # ------------------------------------------------------------------ per tick

    def step(self, obs: dict[str, Any], leader: dict[str, float], t: float) -> ControlStep:
        """Decide this tick. ``obs`` is the processed observation (positions, gripper current and
        the torque estimator's ``*.estimated/tau_ext``); ``t`` is the episode time (s)."""
        if self.phase is None:
            raise RuntimeError("start_episode() must be called first")
        if self._sent is not None:  # this observation answers the previous weighing target
            self._log_weigh_sample(obs, *self._sent)
            self._sent = None
        q = _positions(obs)

        if self.phase == PICK:
            if self._detector.update(t, float(obs["gripper.current_raw"]), self.tcp_z(q)):
                self._begin_program(_positions(leader))
            return self._recorded(ControlStep("teleop"))

        if self.phase in (TO_WEIGH, WEIGH):
            target, weigh_phase, stroke = self._queue.pop(0)
            if self.phase == TO_WEIGH and weigh_phase != "approach":
                self._bounds[TO_WEIGH] = self._frames
                self.phase = WEIGH
            if self.phase == WEIGH:
                self._sent = (weigh_phase, stroke)
            if not self._queue:  # last target: the next tick starts the alignment
                self._bounds[WEIGH] = self._frames + 1
                self.phase = ALIGN
                self._aligned_since = None
                self.report(
                    "Weighing done. Move the leader arm to match the follower "
                    "(errors in deg, leader - follower):\n"
                )
            return self._recorded(ControlStep("script", _as_action(target)))

        if self.phase == ALIGN:
            status = alignment_status(leader, obs, self.align_tol_deg, self.align_gripper_tol)
            joints = "  ".join(f"{m[:8]} {status.errors[m]:+6.1f}" for m in SO_MOTORS)
            hint = "" if status.gripper_ok else "  (close the leader gripper more)"
            self.report(f"\rleader - follower: {joints}{hint}   ")
            if status.aligned:
                self._aligned_since = t if self._aligned_since is None else self._aligned_since
                if t - self._aligned_since >= self.align_hold_s:
                    self.report("\nAligned: place the object with the leader arm.\n")
                    self.phase = PLACE
                    self._bounds[PLACE] = self._frames
                    return self._recorded(ControlStep("teleop"))
            else:
                self._aligned_since = None
            return ControlStep("pause", _as_action(self._hold))

        return self._recorded(ControlStep("teleop"))  # PLACE

    def _recorded(self, step: ControlStep) -> ControlStep:
        self._frames += 1
        return step

    def _begin_program(self, start: np.ndarray) -> None:
        """Queue the move to the weigh pose and the strokes; the current frame ends the pick.

        ``start`` is the leader's command, i.e. the follower's goal: starting from the goal keeps
        the grip (a squeezed object holds the measured gripper position above the goal).
        """
        bottom = self.weigh_pose.copy()
        bottom[5] = start[5]  # keep squeezing as hard as the operator did
        approach = linear_joint_path(start, bottom, self.weigh.approach_speed_deg_s, self.weigh.fps)
        top = np.asarray(self.stroke_top(bottom), dtype=float)
        targets, phases, strokes = build_stroke_trajectory(bottom, top, self.weigh)
        self._queue = [(q, "approach", -1) for q in approach]
        self._queue += list(zip(targets, phases, strokes.tolist(), strict=True))
        self._hold = bottom
        self._bounds[PICK] = self._frames + 1
        self.phase = TO_WEIGH
        self.report("\nLifted: the program moves to the weigh pose and weighs. Let go of the leader.\n")

    def _log_weigh_sample(self, obs: dict[str, Any], weigh_phase: str, stroke: int) -> None:
        tau = np.array([float(obs[f"{j}.estimated/tau_ext"]) for j in STROKE_JOINTS])
        jz = self._jacobian_z(_positions(obs))
        self._log["phase"].append(weigh_phase)
        self._log["stroke"].append(stroke)
        self._log["fz"].append(float(obs["tcp/wrench/fz"]))
        self._log["fz_slef"].append(vertical_force_from_joints(tau, jz))

    def _jacobian_z(self, q: np.ndarray) -> np.ndarray:
        """d(TCP z)/d(shoulder_lift, elbow_flex) in m/rad, by finite differences of ``tcp_z``."""
        out = np.zeros(2)
        h_deg = 0.05
        for i, joint in enumerate(STROKE_JOINTS):
            k = SO_MOTORS.index(joint)
            dq = np.zeros_like(q)
            dq[k] = h_deg
            out[i] = (self.tcp_z(q + dq) - self.tcp_z(q - dq)) / np.deg2rad(2 * h_deg)
        return out

    # ------------------------------------------------------------------ end of episode

    def finish_episode(self) -> dict[str, Any] | None:
        """Segments and weighing summary of a complete episode, or None if it ended before the
        place (the caller discards those frames)."""
        if self.phase != PLACE:
            return None
        frames = {k: np.asarray(v) for k, v in self._log.items()}
        strokes = summarize_strokes(frames, self.weigh)
        b = self._bounds
        return {
            "length": self._frames,
            "segments": {
                PICK: [0, b[PICK]],
                TO_WEIGH: [b[PICK], b[TO_WEIGH]],
                WEIGH: [b[TO_WEIGH], b[WEIGH]],
                PLACE: [b[PLACE], self._frames],
            },
            "strokes": strokes,
            "weigh_means": run_means(strokes),
        }


def append_episode_entry(dataset_root: str | Path, entry: dict[str, Any]) -> None:
    with open(Path(dataset_root) / EPISODES_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def load_episode_entries(dataset_root: str | Path) -> list[dict[str, Any]]:
    """Lines of ``weight_sort_episodes.jsonl``: ``kind`` is ``episode`` or ``empty_reference``."""
    path = Path(dataset_root) / EPISODES_FILE
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass
class WeighFlagsObservationStep(ObservationProcessorStep):
    """Appends ``weighed`` and ``is_heavy`` to the joint positions as ``observation.state`` (8,).

    For the B1 policy (full episode with the weighing result as input). The rollout sets the
    flags with :meth:`set`: (0, 0) until the weighing is classified, then (1, is_heavy) until
    the next object. The flags come last so ``state[:6]`` still lines up with the action for
    relative actions.
    """

    weighed: float = 0.0
    is_heavy: float = 0.0

    def set(self, weighed: bool, is_heavy: bool) -> None:
        self.weighed = float(weighed)
        self.is_heavy = float(is_heavy)

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        obs_features = features.setdefault(PipelineFeatureType.OBSERVATION, {})
        obs_features["observation.state"] = PolicyFeature(
            type=FeatureType.STATE, shape=(len(SO_MOTORS) + len(FLAG_NAMES),)
        )
        return features

    def observation(self, observation: RobotObservation) -> RobotObservation:
        observation["observation.state"] = np.array(
            [*(float(observation[f"{m}.pos"]) for m in SO_MOTORS), self.weighed, self.is_heavy],
            dtype=np.float32,
        )
        return observation
