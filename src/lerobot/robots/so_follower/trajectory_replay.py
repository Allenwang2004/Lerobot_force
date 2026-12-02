"""Replay a recorded demonstration on the SO follower, inside a running program.

Fallback for the weight-sorting task when no policy is ready (docs/project/THOR_TODO.md
section 10.2): pick or place by replaying the action sequence of one episode of the recorded
dataset. Unlike ``lerobot-replay`` this runs inside a program that already holds the arm, so the
follower never loses torque between weighing and placing.

A replayed pick only works when the object sits where it was in that episode.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .leader_alignment import SO_MOTORS, move_joints_linear

logger = logging.getLogger(__name__)


@dataclass
class ReplayClip:
    """Joint targets of one recorded episode.

    Attributes:
        actions: One ``{"<motor>.pos": value}`` per frame (deg; gripper 0-100), at ``fps``.
        task: The episode's instruction, to check that the right episode was chosen.
        source: Where it came from, e.g. ``"user/weight_sort episode 3"``.
    """

    actions: list[dict[str, float]]
    fps: float
    task: str
    source: str
    duration_s: float = field(init=False)

    def __post_init__(self) -> None:
        if not self.actions:
            raise ValueError(f"Replay clip {self.source} has no frames")
        self.duration_s = len(self.actions) / self.fps


def clip_from_array(actions: np.ndarray, names: list[str], fps: float, task: str, source: str) -> ReplayClip:
    """Build a clip from an action array.

    Args:
        actions: (T, D) float array; columns named by ``names``.
        names: Action names of the dataset, must include ``<motor>.pos`` for the six SO motors.
    """
    keys = [f"{m}.pos" for m in SO_MOTORS]
    missing = [k for k in keys if k not in names]
    if missing:
        raise ValueError(f"{source}: action columns {missing} missing (has {names})")
    columns = [names.index(k) for k in keys]
    frames = [{k: float(row[c]) for k, c in zip(keys, columns, strict=True)} for row in np.asarray(actions)]
    return ReplayClip(frames, float(fps), task, source)


def load_replay_clip(repo_id: str, root: str | Path | None, episode: int) -> ReplayClip:
    """Action sequence of one episode of a LeRobot dataset (videos are not downloaded).

    ``root`` is a local dataset folder; a leading ``~`` is expanded (the shell does not expand it
    inside ``--flag=~/path``). A ``root`` that does not exist is an error instead of a silent fall
    back to downloading ``repo_id`` from the Hub. ``root=None`` uses the Hub / default cache.
    """
    from lerobot.datasets import LeRobotDataset
    from lerobot.utils.constants import ACTION

    if root is not None:
        root = Path(root).expanduser()
        if not (root / "meta" / "info.json").is_file():
            raise FileNotFoundError(
                f"No LeRobot dataset at {root} (missing meta/info.json). Check --strategy.replay_root; "
                "use $HOME instead of ~ if the path is not expanded"
            )
    dataset = LeRobotDataset(repo_id, root=root, episodes=[episode], download_videos=False)
    column = dataset.select_columns(ACTION)
    actions = np.stack([np.asarray(column[i][ACTION], dtype=float) for i in range(len(column))])
    tasks = list(dataset.meta.episodes[episode]["tasks"])
    clip = clip_from_array(
        actions,
        list(dataset.features[ACTION]["names"]),
        dataset.fps,
        " | ".join(tasks),
        f"{repo_id} episode {episode}",
    )
    logger.info(
        "Loaded %s: %d frames (%.1f s), task %r", clip.source, len(clip.actions), clip.duration_s, clip.task
    )
    return clip


def play_clip(
    robot: Any,
    clip: ReplayClip,
    approach_speed_deg_s: float = 20.0,
    start: dict[str, float] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> int:
    """Move to the clip's first frame, then send every frame at the clip's rate.

    Args:
        robot: Needs ``get_observation()`` and ``send_action(dict)``.
        start: Where the approach starts (see ``move_joints_linear``); pass the servo goals when
            the arm is loaded.
        should_stop: Polled every frame; True ends the replay early.

    Returns:
        Number of frames sent (all of them unless stopped).
    """
    from lerobot.utils.robot_utils import precise_sleep

    move_joints_linear(robot, clip.actions[0], speed_per_s=approach_speed_deg_s, fps=clip.fps, start=start)
    period = 1.0 / clip.fps
    for i, action in enumerate(clip.actions):
        t0 = time.perf_counter()
        if should_stop is not None and should_stop():
            logger.warning("Replay of %s stopped at frame %d/%d", clip.source, i, len(clip.actions))
            return i
        robot.send_action(dict(action))
        precise_sleep(max(0.0, period - (time.perf_counter() - t0)))
    return len(clip.actions)
