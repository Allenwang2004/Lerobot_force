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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import ObservationProcessorStep, RobotObservation

from .dynamics.weigh_routine import (
    FEATURES,
    STROKE_JOINTS,
    WeighRoutineConfig,
    approach_waypoints,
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
# Joint velocities in the B1 state (deg/s, the servos' Present_Velocity, no estimator needed):
# the two joints that make the weighing stroke, so the policy sees whether it is going up or down
# where the positions are the same both ways (real E033 recordings: sign matches the motion 96-97 %).
VELOCITY_NAMES = ("shoulder_lift.vel_hw", "elbow_flex.vel_hw")
# Stages the B1 policy outputs after its six joint targets (one-hot, ``flags`` datasets): the
# rollout reads them to know where the policy is in the episode and which frames are the weighing
# stroke's up and down moves. The names do not end in ``.pos`` (the follower ignores them) and
# contain "stage" (train with --policy.relative_exclude_joints including "stage": kept absolute).
STAGES = ("pick", "to_weigh", "weigh_rest", "weigh_up", "weigh_top", "weigh_down", "place")
STAGE_NAMES = tuple(f"stage/{stage}" for stage in STAGES)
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
        # What the last update saw, for the operator's status line (not used by the decision).
        self.last_current: float | None = None
        self.last_lift_m: float | None = None  # TCP height above the squeeze start; None = not squeezing
        self.last_held_s = 0.0  # how long squeeze + lift have held so far

    def update(self, t: float, gripper_current: float, tcp_z: float) -> bool:
        """Feed one sample (time s, raw gripper current, TCP height m); True once grasped."""
        if not self._ready:
            raise RuntimeError("GraspDetector.reset() must be called first")
        self.last_current = gripper_current
        self.last_held_s = 0.0
        if gripper_current <= self.min_current:
            self._z_grasp = None  # squeeze lost: the next squeeze is a new grasp
            self._since = None
            self.last_lift_m = None
            return False
        if self._z_grasp is None:
            self._z_grasp = tcp_z
        self.last_lift_m = tcp_z - self._z_grasp
        if self.last_lift_m < self.lift_min_m:
            self._since = None
            return False
        self._since = t if self._since is None else self._since
        self.last_held_s = t - self._since
        return self.last_held_s >= self.hold_s

    def status(self) -> str:
        """One-line summary of the last update for the operator: what is still missing."""
        if self.last_current is None:
            return "pick: waiting for data"
        current = f"grip current {self.last_current:5.1f} (need > {self.min_current:g})"
        if self.last_lift_m is None:
            return f"pick: {current} -> close the leader gripper more"
        lift = f"lift since grasp {self.last_lift_m * 100:5.1f} cm (need {self.lift_min_m * 100:.1f})"
        if self.last_lift_m < self.lift_min_m:
            return f"pick: {current} | {lift} -> lift higher"
        return f"pick: {current} | {lift} | holding {self.last_held_s:.1f}/{self.hold_s:.1f} s -> keep still"


def linear_joint_path(start: np.ndarray, goal: np.ndarray, speed_deg_s: float, fps: float) -> np.ndarray:
    """Per-frame targets (N, 6) from ``start`` to ``goal`` (deg; gripper excluded from the speed).

    The arm joint that travels furthest sets the duration; the last row equals ``goal``.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    distance = float(np.max(np.abs(goal[:5] - start[:5])))
    n = max(1, int(np.ceil(distance / speed_deg_s * fps)))
    return np.asarray([start + s * (goal - start) for s in np.linspace(0.0, 1.0, n + 1)[1:]])


def height_strokes(
    tcp_z: np.ndarray,
    forces: dict[str, np.ndarray],
    fps: float,
    min_speed_m_s: float = 0.02,
    min_run_s: float = 0.5,
    edge_s: float = 0.25,
    t: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Stroke means found from the TCP height alone (no schedule), same rows as ``summarize_strokes``.

    A frame moves up (down) when the TCP rises (falls) faster than ``min_speed_m_s``; runs shorter
    than ``min_run_s`` are ignored; each up run and the next down run form one stroke; the first
    ``edge_s`` of every run is dropped. Used where the policy makes the stroke, so the recorded
    (scripted) and the deployed (policy) weighings are cut the same way.

    Args:
        tcp_z: (T,) TCP height in m, one value per frame.
        forces: ``FEATURES`` -> (T,) vertical force in N.
        fps: frame rate of evenly spaced samples (used when ``t`` is None).
        t: (T,) sample times in s, for unevenly spaced samples (the rollout's loop).
    """
    z = np.asarray(tcp_z, dtype=float)
    if len(z) < 3:
        return []
    times = np.arange(len(z)) / fps if t is None else np.asarray(t, dtype=float)
    period = float(np.median(np.diff(times)))
    speed = np.gradient(z, times)
    direction = np.where(speed > min_speed_m_s, 1, np.where(speed < -min_speed_m_s, -1, 0))
    runs = []  # (direction, start, end)
    start = 0
    for i in range(1, len(z) + 1):
        if i == len(z) or direction[i] != direction[start]:
            if direction[start] != 0 and times[i - 1] - times[start] + period >= min_run_s - 1e-9:
                runs.append((int(direction[start]), start, i))
            start = i
    rows: list[dict[str, Any]] = []
    stroke = -1
    for sign, a, b in runs:
        if sign > 0:
            stroke += 1
        elif stroke < 0:
            continue  # a down run before the first up run is the approach, not a stroke
        idx = np.arange(a, b)[times[a:b] >= times[a] + edge_s - 1e-9]
        if len(idx) == 0:
            continue
        row: dict[str, Any] = {
            "stroke": stroke,
            "direction": "up" if sign > 0 else "down",
            "n_frames": len(idx),
        }
        for f in FEATURES:
            row[f] = float(np.mean(np.asarray(forces[f])[idx]))
        rows.append(row)
    return rows


def stage_strokes(
    stages: list[str], t: np.ndarray, forces: dict[str, np.ndarray], edge_s: float
) -> list[dict[str, Any]]:
    """Stroke rows (as ``summarize_strokes``) from per-sample stage labels (``weigh_up`` /
    ``weigh_down``, e.g. the policy's stage outputs): every up run starts a stroke, the first
    ``edge_s`` of each run is dropped.

    Args:
        stages: (T,) stage names. t: (T,) sample times in s. forces: ``FEATURES`` -> (T,) N.
    """
    times = np.asarray(t, dtype=float)
    rows: list[dict[str, Any]] = []
    stroke, start = -1, 0
    for i in range(1, len(stages) + 1):
        if i < len(stages) and stages[i] == stages[start]:
            continue
        label = stages[start]
        if label == "weigh_up":
            stroke += 1
        if label in ("weigh_up", "weigh_down") and stroke >= 0:
            idx = np.arange(start, i)[times[start:i] >= times[start] + edge_s - 1e-9]
            if len(idx):
                row: dict[str, Any] = {
                    "stroke": stroke,
                    "direction": "up" if label == "weigh_up" else "down",
                    "n_frames": len(idx),
                }
                for f in FEATURES:
                    row[f] = float(np.mean(np.asarray(forces[f])[idx]))
                rows.append(row)
        start = i
    return rows


def stage_of_frame(entry: dict[str, Any], frame: int, n_strokes: int | None = None) -> str:
    """Stage label of a recorded frame (``weight_sort_episodes.jsonl`` entry, source frame index).

    The weighing is split by the schedule: before the first stroke and between strokes
    ``weigh_rest``, then per stroke ``weigh_up``, ``weigh_top``, ``weigh_down``; from the end of
    the last kept down move (``n_strokes``, None = all) the frames are ``place``, as ``weighed``
    flips there (``weight_sort_dataset.flag_outputs``).
    """
    seg = entry["segments"]
    if frame < seg["pick"][1]:
        return "pick"
    if frame < seg["to_weigh"][1]:
        return "to_weigh"
    blocks = entry["stroke_blocks"]
    kept = len(blocks) if n_strokes is None else n_strokes
    if frame >= blocks[kept - 1][1] or frame >= seg["weigh"][1]:
        return "place"
    weigh = entry["weigh"]
    n_hold = int(round(weigh["hold_s"] * weigh["fps"]))
    n_move = max(2, int(round(weigh["stroke_duration_s"] * weigh["fps"])))
    for start, end in blocks:
        if start <= frame < end:
            k = frame - start
            if k < n_hold:
                return "weigh_rest"
            if k < n_hold + n_move:
                return "weigh_up"
            if k < 2 * n_hold + n_move:
                return "weigh_top"
            return "weigh_down"
    return "weigh_rest"


def weighing_summaries(frames: dict[str, np.ndarray], cfg: WeighRoutineConfig) -> dict[str, Any]:
    """Stroke rows and run means cut by the schedule (``phase``/``stroke``) and by the TCP height.

    ``frames`` needs ``phase``, ``stroke``, ``tcp_z`` and every name in ``FEATURES``.
    """
    by_schedule = summarize_strokes(frames, cfg)
    by_height = height_strokes(
        frames["tcp_z"],
        {f: frames[f] for f in FEATURES},
        cfg.fps,
        min_run_s=cfg.stroke_duration_s / 2,
        edge_s=cfg.edge_s,
    )
    return {
        "strokes": by_schedule,
        "weigh_means": run_means(by_schedule),
        "strokes_height": by_height,
        "weigh_means_height": run_means(by_height),
    }


def stroke_blocks(weigh_start: int, cfg: WeighRoutineConfig) -> list[list[int]]:
    """Frame ranges [start, end) of every stroke (hold, up, hold, down) of a scripted weighing.

    Follows ``build_stroke_trajectory``: warm-up, then per stroke 2 holds and 2 moves, then a final
    hold. Cutting out strokes 1..n-1 leaves a continuous one-stroke weighing (each block starts and
    ends at the weigh pose).
    """
    n_hold = int(round(cfg.hold_s * cfg.fps))
    n_move = max(2, int(round(cfg.stroke_duration_s * cfg.fps)))
    first = weigh_start + int(round(cfg.warmup_s * cfg.fps))
    size = 2 * (n_hold + n_move)
    return [[first + k * size, first + (k + 1) * size] for k in range(cfg.n_strokes)]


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
class EndPoseCheck:
    """Where a recorded place must end, as in the sim data.

    Boxes 1..n-1 of a stack: the arm waits at the next box's ready point (sim planner
    ``ready_pose``): TCP at least ``ready_min_z_m`` high, within ``ready_max_dist_m`` (horizontal)
    of the stack centre, gripper open and empty. The stack's last box: the rest pose, every arm
    joint within ``rest_tol_deg``. Lengths in m in the URDF base frame, angles in deg.
    """

    tcp_position: Callable[[np.ndarray], np.ndarray]  # (6,) deg -> (3,) m
    stack_xy_m: tuple[float, float] = (0.3146, 0.0)  # sim layout.py: 25 cm past the base front edge
    ready_min_z_m: float = 0.12  # sim ready point: TCP at least 13 cm (planner ready_z_m), 1 cm slack
    ready_max_dist_m: float = 0.12  # sim ready point: 4-10 cm from the box centre
    open_gripper_min: float = 50.0  # the sim ends with the gripper open (100)
    max_gripper_current: float = 10.0  # empty: no squeeze
    rest_pose: tuple[float, ...] = (-8.5, -101.5, 96.8, 79.3, 86.5, 0.4)  # sim kinematics REST_POSE_REAL
    rest_tol_deg: float = 10.0

    def blocker(self, obs: dict[str, Any], last_box: bool) -> str | None:
        q = _positions(obs)
        if last_box:
            error = np.abs(q[:5] - np.asarray(self.rest_pose)[:5])
            if float(error.max()) > self.rest_tol_deg:
                worst = SO_MOTORS[int(error.argmax())]
                return (
                    f"last box of the stack: go back to the rest pose ({worst} is {error.max():.0f} deg off)"
                )
            return None
        xyz = np.asarray(self.tcp_position(q), dtype=float)
        dist = float(np.hypot(*(xyz[:2] - np.asarray(self.stack_xy_m))))
        reasons = []
        if xyz[2] < self.ready_min_z_m:
            reasons.append(
                f"raise the gripper (TCP {xyz[2] * 100:.0f} cm, needs {self.ready_min_z_m * 100:.0f})"
            )
        if dist > self.ready_max_dist_m:
            reasons.append(
                f"move over the stack ({dist * 100:.0f} cm away, max {self.ready_max_dist_m * 100:.0f})"
            )
        if float(obs["gripper.pos"]) < self.open_gripper_min:
            reasons.append("open the gripper")
        if float(obs["gripper.current_raw"]) > self.max_gripper_current:
            reasons.append("the gripper still holds something")
        return "; ".join(reasons) or None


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
    # Messages carry their own newlines; status lines start with "\r" and are overwritten in place.
    report: Callable[[str], None] = field(default=lambda text: print(text, end="", flush=True))
    status_period_s: float = 0.25  # how often the pick status line is refreshed
    # Where the place must end (as in the sim, sim/scripts/generate_demos.py): above the stack at
    # the next box's ready point, or at the rest pose after the stack's last box. None: no check.
    end_pose: EndPoseCheck | None = None

    def __post_init__(self) -> None:
        self.weigh_pose = np.asarray(self.weigh_pose, dtype=float)
        self._detector = GraspDetector(self.min_gripper_current, self.grasp_hold_s, self.lift_min_m)
        self.phase: str | None = None

    def start_episode(self, last_box: bool = False) -> None:
        """``last_box``: the stack's last box (the place ends at the rest pose, not the ready point)."""
        self.last_box = last_box
        self.last_obs: dict[str, Any] | None = None
        self.phase = PICK
        self._detector.reset()
        self._frames = 0  # recorded frames so far
        self._bounds: dict[str, int] = {}
        self._queue: list[tuple[np.ndarray, str, int]] = []  # (target, weigh phase, stroke)
        self._hold: np.ndarray | None = None
        self._sent: tuple[str, int] | None = None  # weigh phase / stroke of the last sent target
        self._log: dict[str, list] = {"phase": [], "stroke": [], "tcp_z": [], **{f: [] for f in FEATURES}}
        self._aligned_since: float | None = None
        self._status_at: float | None = None

    # ------------------------------------------------------------------ per tick

    def step(self, obs: dict[str, Any], leader: dict[str, float], t: float) -> ControlStep:
        """Decide this tick. ``obs`` is the processed observation (positions, gripper current and
        the torque estimator's ``*.estimated/tau_ext``); ``t`` is the episode time (s)."""
        if self.phase is None:
            raise RuntimeError("start_episode() must be called first")
        self.last_obs = obs
        if self._sent is not None:  # this observation answers the previous weighing target
            self._log_weigh_sample(obs, *self._sent)
            self._sent = None
        q = _positions(obs)

        if self.phase == PICK:
            if self._detector.update(t, float(obs["gripper.current_raw"]), self.tcp_z(q)):
                self._begin_program(_positions(leader))
            elif self._status_at is None or t - self._status_at >= self.status_period_s:
                self._status_at = t
                self.report(f"\r{self._detector.status():<118}")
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

    def end_blocker(self) -> str | None:
        """Why the episode may not end yet (checked on the last observation), or None.

        Only the place is checked; ending earlier discards the episode anyway.
        """
        if self.phase != PLACE or self.end_pose is None or self.last_obs is None:
            return None
        return self.end_pose.blocker(self.last_obs, self.last_box)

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
        # The elbow arrives from a larger angle, as in every weighing (approach_waypoints): after a
        # lift it would otherwise come from below and read the still elbow in the other friction state.
        approach_legs, leg_start = [], np.asarray(start, dtype=float)
        for waypoint in approach_waypoints(leg_start, bottom, self.weigh.elbow_approach_from_deg):
            approach_legs.append(linear_joint_path(leg_start, waypoint, self.weigh.approach_speed_deg_s, self.weigh.fps))
            leg_start = waypoint
        approach = np.concatenate(approach_legs)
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
        q = _positions(obs)
        jz = self._jacobian_z(q)
        self._log["tcp_z"].append(self.tcp_z(q))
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
        b = self._bounds
        if b[WEIGH] - b[TO_WEIGH] != len(frames["fz"]):
            raise RuntimeError("weighing log and weigh segment differ in length")
        return {
            "length": self._frames,
            "segments": {
                PICK: [0, b[PICK]],
                TO_WEIGH: [b[PICK], b[TO_WEIGH]],
                WEIGH: [b[TO_WEIGH], b[WEIGH]],
                PLACE: [b[PLACE], self._frames],
            },
            "stroke_blocks": stroke_blocks(b[TO_WEIGH], self.weigh),
            "weigh": asdict(self.weigh),
            **weighing_summaries(frames, self.weigh),
        }


@dataclass
class PolicyWeighMonitor:
    """Watches a policy that weighs by itself (B1, one stroke) and says when the stroke is done.

    Phases: ``pick`` until :class:`GraspDetector` fires; ``approach`` until the arm joints are
    within ``arrive_tol_deg`` of the weigh pose; ``weigh`` while it logs the TCP height, the
    vertical forces and (``use_stages``) the policy's stage output; then ``done``, or ``failed``
    after ``timeout_s`` in ``weigh``. No hardware access: the rollout feeds every tick.

    The height check: the TCP has risen ``min_rise_m`` and come back within ``return_tol_m`` of
    where the weighing started. Without stages it alone ends the weighing. With stages the
    policy's stages decide (it has output ``weigh_up``, ``weigh_down`` and then ``place``) and
    the height check must agree: done once both hold; if the height check holds but the stages
    have not followed within ``stage_wait_s``, done on the height check alone (``done_by``
    says which). The B1 data flips ``weighed`` where the down move ends, so neither waits for
    the arm to settle.
    """

    weigh_pose: np.ndarray  # (6,) deg; only the five arm joints are compared
    fps: float  # nominal loop rate; the stroke is cut with the logged times
    min_gripper_current: float = 10.0
    grasp_hold_s: float = 0.5
    lift_min_m: float = 0.08
    arrive_tol_deg: float = 5.0
    min_rise_m: float = 0.06
    return_tol_m: float = 0.01
    timeout_s: float = 20.0
    use_stages: bool = False
    stage_wait_s: float = 1.0

    def __post_init__(self) -> None:
        self.weigh_pose = np.asarray(self.weigh_pose, dtype=float)
        self._detector = GraspDetector(self.min_gripper_current, self.grasp_hold_s, self.lift_min_m)
        self.reset()

    def reset(self) -> None:
        self.phase = PICK
        self._detector.reset()
        self.log: dict[str, list] = {"t": [], "tcp_z": [], "stage": [], **{f: [] for f in FEATURES}}
        self._t0: float | None = None
        self._height_done_at: float | None = None
        self.done_by = ""
        self.cut_by = ""

    def update(
        self,
        t: float,
        q: np.ndarray,
        gripper_current: float,
        tcp_z: float,
        forces: dict[str, float],
        stage: str | None = None,
    ) -> str:
        """Feed one tick (time s, joints (6,) deg, raw gripper current, TCP height m, ``FEATURES``
        forces N, the policy's current stage or None); returns the phase after it."""
        if self.phase == PICK:
            if self._detector.update(t, gripper_current, tcp_z):
                self.phase = "approach"
        elif self.phase == "approach":
            if float(np.max(np.abs(np.asarray(q)[:5] - self.weigh_pose[:5]))) <= self.arrive_tol_deg:
                self.phase = WEIGH
                self._t0 = t
        elif self.phase == WEIGH:
            self.log["t"].append(t)
            self.log["tcp_z"].append(tcp_z)
            self.log["stage"].append(stage or "")
            for f in FEATURES:
                self.log[f].append(float(forces[f]))
            z = np.asarray(self.log["tcp_z"])
            if self._height_done_at is None and (
                z.max() - z[0] >= self.min_rise_m and abs(tcp_z - z[0]) <= self.return_tol_m
            ):
                self._height_done_at = t
            if self._height_done_at is not None:
                if not self.use_stages:
                    self.phase, self.done_by = "done", "height"
                elif self._stages_done():
                    self.phase, self.done_by = "done", "stages+height"
                elif t - self._height_done_at >= self.stage_wait_s:
                    self.phase, self.done_by = "done", "height (stages did not follow)"
            if self.phase == WEIGH and self._t0 is not None and t - self._t0 > self.timeout_s:
                self.phase = "failed"
        return self.phase

    def _stages_done(self) -> bool:
        stages = self.log["stage"]
        return bool(stages) and stages[-1] == "place" and {"weigh_up", "weigh_down"} <= set(stages)

    def strokes(self, cfg: WeighRoutineConfig) -> list[dict[str, Any]]:
        """Stroke rows of the logged weighing. With stages: cut where the policy said up / down
        (as the recordings' schedule cut: classifier ``segmentation`` "schedule"), if that gives
        both; otherwise cut by the TCP height as the recordings' height cut (half the scripted
        stroke duration, ``cfg.edge_s``; ``segmentation`` "height"). ``cut_by`` says which."""
        log = {k: np.asarray(v) for k, v in self.log.items()}
        forces = {f: log[f] for f in FEATURES}
        if self.use_stages:
            rows = stage_strokes(list(log["stage"]), log["t"], forces, cfg.edge_s)
            if {r["direction"] for r in rows} == {"up", "down"}:
                self.cut_by = "stages"
                return rows
        self.cut_by = "height"
        return height_strokes(
            log["tcp_z"], forces, self.fps, min_run_s=cfg.stroke_duration_s / 2, edge_s=cfg.edge_s, t=log["t"]
        )


def append_episode_entry(dataset_root: str | Path, entry: dict[str, Any]) -> None:
    with open(Path(dataset_root) / EPISODES_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def load_episode_entries(dataset_root: str | Path) -> list[dict[str, Any]]:
    """Lines of ``weight_sort_episodes.jsonl``: ``kind`` is ``episode`` or ``empty_reference``."""
    path = Path(dataset_root) / EPISODES_FILE
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass
class WeighFlagsObservationStep(ObservationProcessorStep):
    """Builds the B1 ``observation.state`` (10,): six joint positions (deg), the ``VELOCITY_NAMES``
    joint velocities (deg/s), ``weighed`` and ``is_heavy``; the layout of
    ``hpi_weight_sort_dataset.py flags``.

    The rollout sets the flags with :meth:`set`: (0, 0) until the weighing is classified, then
    (1, is_heavy) until the next object. The positions come first so ``state[:6]`` still lines up
    with the action for relative actions.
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
            type=FeatureType.STATE, shape=(len(SO_MOTORS) + len(VELOCITY_NAMES) + len(FLAG_NAMES),)
        )
        return features

    def observation(self, observation: RobotObservation) -> RobotObservation:
        observation["observation.state"] = np.array(
            [
                *(float(observation[f"{m}.pos"]) for m in SO_MOTORS),
                *(float(observation[name]) for name in VELOCITY_NAMES),
                self.weighed,
                self.is_heavy,
            ],
            dtype=np.float32,
        )
        return observation
