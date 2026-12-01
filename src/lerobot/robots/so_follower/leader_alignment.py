"""Move the SO follower to a saved pose and wait until the leader arm matches it.

Used where control passes between a program and a human teleoperator without dropping the
arm: recording "place" demonstrations that must start from the weighing pose
(docs/project/THOR_TODO.md section 8), and the weight-sorting rollout. The follower keeps its
torque the whole time; when control returns to the leader, the leader already sits at the
follower's pose, so the follower does not jump.

Positions use the robot's own units: degrees for the arm joints, 0-100 for the gripper.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SO_MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def load_pose_file(path: str | Path, robot_id: str | None = None) -> dict[str, float]:
    """Joint positions saved by ``scripts/hpi_weigh_routine.py set_pose``.

    Returns:
        ``{"<motor>.pos": value}`` for the six SO motors (deg; gripper 0-100).
    """
    doc = json.loads(Path(path).read_text())
    if robot_id is not None and doc.get("robot_id") != robot_id:
        raise ValueError(f"Pose file {path} was saved for robot_id={doc.get('robot_id')!r}, not {robot_id!r}")
    return {f"{m}.pos": float(doc["joints_deg"][m]) for m in SO_MOTORS}


def read_goal_positions(robot: Any) -> dict[str, float]:
    """The servos' current goal positions, i.e. the last commanded targets.

    Under load (gravity, a squeezed object) the goal and the measured position differ, and that
    difference is what holds the arm up and keeps the gripper squeezing. Start program moves from
    the goal, not the measured position, so the first step does not relax the arm or the grip.
    ``robot`` is an SO follower or a wrapper exposing it as ``.inner``.

    Returns:
        ``{"<motor>.pos": value}`` for the six SO motors (deg; gripper 0-100).
    """
    inner = getattr(robot, "inner", robot)
    goal = inner.bus.sync_read("Goal_Position", num_retry=inner.config.num_read_retries)
    return {f"{m}.pos": float(goal[m]) for m in SO_MOTORS}


def move_joints_linear(
    robot: Any,
    target: dict[str, float],
    speed_per_s: float = 20.0,
    fps: float = 30.0,
    on_step: Callable[[], Any] | None = None,
    start: dict[str, float] | None = None,
    immediate: Iterable[str] = (),
) -> None:
    """Move to ``target`` along a straight line in joint space at a bounded speed.

    The joint that has to travel furthest sets the duration (``speed_per_s`` in deg/s, or
    gripper units/s). ``on_step`` is called once per step after the command (e.g. to keep an
    estimator fed). ``robot`` needs ``get_observation()`` and ``send_action(dict)``.

    Args:
        start: Where the line starts; defaults to the measured positions. Pass
            :func:`read_goal_positions` when the arm is loaded.
        immediate: Keys commanded at their target from the first step instead of interpolated
            (e.g. ``"gripper.pos"`` when closing harder on a held object). They do not set the duration.
    """
    from lerobot.utils.robot_utils import precise_sleep

    immediate = set(immediate)
    if start is None:
        start = robot.get_observation()
    keys = [k for k in target if k not in immediate]
    begin = np.array([float(start[k]) for k in keys])
    goal = np.array([float(target[k]) for k in keys])
    distance = float(np.max(np.abs(goal - begin))) if keys else 0.0
    n = max(1, int(np.ceil(distance / speed_per_s * fps)))
    fixed = {k: float(target[k]) for k in target if k in immediate}
    for s in np.linspace(0.0, 1.0, n + 1)[1:]:
        t0 = time.perf_counter()
        q = begin + s * (goal - begin)
        robot.send_action({**{k: float(v) for k, v in zip(keys, q, strict=True)}, **fixed})
        if on_step is not None:
            on_step()
        precise_sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))


@dataclass
class AlignmentStatus:
    aligned: bool
    worst_joint: str
    worst_error: float  # deg for arm joints
    gripper_ok: bool
    errors: dict[str, float]  # leader - follower, per motor


def alignment_status(
    leader: dict[str, float],
    follower: dict[str, float],
    tol_deg: float,
    gripper_tol: float,
) -> AlignmentStatus:
    """Compare leader and follower positions.

    Arm joints must agree within ``tol_deg``. The gripper is one-sided: the leader may be more
    closed than the follower (the follower keeps squeezing a held item) but not more open by
    more than ``gripper_tol`` (the follower would loosen and could drop the item).
    """
    errors = {m: float(leader[f"{m}.pos"]) - float(follower[f"{m}.pos"]) for m in SO_MOTORS}
    arm = {m: abs(e) for m, e in errors.items() if m != "gripper"}
    worst = max(arm, key=lambda m: arm[m])
    gripper_ok = errors["gripper"] <= gripper_tol
    return AlignmentStatus(
        aligned=arm[worst] <= tol_deg and gripper_ok,
        worst_joint=worst,
        worst_error=arm[worst],
        gripper_ok=gripper_ok,
        errors=errors,
    )


def wait_for_leader_alignment(
    robot: Any,
    teleop: Any,
    tol_deg: float = 3.0,
    gripper_tol: float = 2.0,
    hold_s: float = 1.0,
    fps: float = 10.0,
    should_abort: Callable[[], bool] | None = None,
    report: Callable[[str], None] = print,
) -> bool:
    """Block until the leader matches the follower for ``hold_s`` seconds.

    The follower is not commanded here, so it holds its last goal. Prints the per-joint error
    (leader - follower) so the operator can move the leader into place.

    Returns:
        True when aligned, False when ``should_abort()`` became true first.
    """
    from lerobot.utils.robot_utils import precise_sleep

    aligned_since = None
    while True:
        t0 = time.perf_counter()
        if should_abort is not None and should_abort():
            return False
        status = alignment_status(teleop.get_action(), robot.get_observation(), tol_deg, gripper_tol)
        joints = "  ".join(f"{m[:8]} {status.errors[m]:+6.1f}" for m in SO_MOTORS)
        hint = "" if status.gripper_ok else "  (close the leader gripper more)"
        report(f"\rleader - follower: {joints}{hint}   ")
        if status.aligned:
            aligned_since = aligned_since or t0
            if t0 - aligned_since >= hold_s:
                report("\n")
                return True
        else:
            aligned_since = None
        precise_sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))
