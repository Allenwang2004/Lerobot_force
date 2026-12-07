"""Derived datasets from full weight-sorting episodes (one box per episode: pick, weigh, place).

Two outputs, used by the two training methods (docs/project/TODO_weight_sorting.md):

  split  "Pick up the object" + "Place the object in the left/right bin" episodes; the move to the
         weigh pose and the weighing strokes are left out (method A, sim and real).
  flags  The full episodes with joint velocities, ``weighed`` and ``is_heavy`` appended to the
         positions in ``observation.state``: (0, 0) until the last down move of the weighing
         ends, then (1, is_heavy); and the one-hot stage (``STAGES``) appended to the action
         (method B1, real only; see ``flag_outputs``).

Frame ranges come from the ``segments`` of each episode (sim: ``generation.json``; real:
``weight_sort_episodes.jsonl``, see ``weight_sort_episode.py``). LeRobot has no frame-slicing
tool, so the videos are decoded and encoded again (images differ slightly; other columns are
copied exactly). The source dataset is never modified.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np

from lerobot.datasets import LeRobotDataset
from lerobot.utils.constants import DEFAULT_FEATURES

from .weight_sort_episode import FLAG_NAMES, STAGE_NAMES, STAGES, stage_of_frame

logger = logging.getLogger(__name__)

SPLIT_PARTS = ("pick", "place")  # kept, in this order; "to_weigh" and "weigh" are dropped


@dataclass
class OutputEpisode:
    """One episode of the derived dataset: frames [start, end) of ``source_episode``.

    ``flags`` maps a source frame index to the (weighed, is_heavy) values appended to the state;
    None keeps the state as it is. ``stage`` maps it to a stage name (``STAGES``) whose one-hot is
    appended to the action; None keeps the action. Frames inside a ``drop`` range [start, end)
    are left out.
    """

    source_episode: int
    start: int
    end: int
    task: str
    flags: Callable[[int], tuple[float, float]] | None = None
    drop: list[tuple[int, int]] = field(default_factory=list)
    stage: Callable[[int], str] | None = None


def episode_frames(dataset: LeRobotDataset, episode: int, key: str) -> Iterator[np.ndarray]:
    """Decoded frames (H, W, 3) uint8 of one episode of video feature ``key``, in order."""
    assert dataset.meta.episodes is not None
    meta = dataset.meta.episodes[episode]
    start = float(meta[f"videos/{key}/from_timestamp"])
    count = int(meta["length"])
    half_frame = 0.5 / dataset.fps
    with av.open(str(dataset.root / dataset.meta.get_video_file_path(episode, key))) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream, backward=True, any_frame=False)
        n = 0
        for frame in container.decode(stream):
            if frame.time < start - half_frame:
                continue
            yield frame.to_ndarray(format="rgb24")
            n += 1
            if n == count:
                return
    raise ValueError(f"episode {episode} {key}: {n} of {count} frames in the video")


def split_outputs(entries: list[dict[str, Any]]) -> list[OutputEpisode]:
    """Pick and place episodes of every entry (entry i = source episode i)."""
    out = []
    for i, entry in enumerate(entries):
        for part in SPLIT_PARTS:
            start, end = entry["segments"][part]
            out.append(OutputEpisode(i, start, end, entry["split_tasks"][part]))
    return out


def flag_outputs(
    entries: list[dict[str, Any]],
    task: str,
    keep_strokes: int | None = None,
    pre_stroke_hold_s: float | None = None,
) -> list[OutputEpisode]:
    """Whole episodes with (weighed, is_heavy) = (0, 0) until the last kept down move ends, then
    (1, is_heavy).

    ``weighed`` flips where the last down move ends, not after the hold that follows: otherwise the
    arm resting at the weigh pose before the first stroke and after the last one would look the
    same to the policy (both 0) although one goes up next and the other goes to the place.

    ``keep_strokes`` (e.g. 1) cuts out the later weighing strokes (``stroke_blocks`` of the entry),
    so the episode weighs only that many times; None keeps them all. ``pre_stroke_hold_s`` keeps
    only that much of the rest at the weigh pose before the first stroke (recorded: warm-up plus a
    hold, 2.5 s); the end of the rest is cut, the arm is still there. None keeps it all.
    """
    out = []
    for i, entry in enumerate(entries):
        blocks = entry["stroke_blocks"]
        n_kept = len(blocks) if keep_strokes is None else keep_strokes
        if not 1 <= n_kept <= len(blocks):
            raise ValueError(f"keep_strokes must be 1..{len(blocks)}")
        drop: list[tuple[int, int]] = []
        if pre_stroke_hold_s is not None:
            weigh = entry["weigh"]
            first_move = blocks[0][0] + int(round(weigh["hold_s"] * weigh["fps"]))
            keep_until = int(entry["segments"]["weigh"][0]) + int(round(pre_stroke_hold_s * weigh["fps"]))
            if keep_until < first_move:
                drop.append((keep_until, first_move))
        if n_kept < len(blocks):
            drop.append((blocks[n_kept][0], blocks[-1][1]))
        weighed_from = int(blocks[n_kept - 1][1])  # the last kept down move ends here
        heavy = float(bool(entry["is_heavy"]))

        def flags(frame: int, weighed_from: int = weighed_from, heavy: float = heavy) -> tuple[float, float]:
            return (1.0, heavy) if frame >= weighed_from else (0.0, 0.0)

        def stage(frame: int, entry: dict[str, Any] = entry, n_kept: int = n_kept) -> str:
            return stage_of_frame(entry, frame, n_kept)

        out.append(OutputEpisode(i, 0, int(entry["length"]), task, flags, drop, stage))
    return out


def check_entries(dataset: LeRobotDataset, entries: list[dict[str, Any]]) -> None:
    """Entry i must describe source episode i: same length, segments inside it."""
    assert dataset.meta.episodes is not None
    if len(entries) != dataset.meta.total_episodes:
        raise ValueError(f"{len(entries)} entries for {dataset.meta.total_episodes} episodes")
    for i, entry in enumerate(entries):
        length = int(dataset.meta.episodes[i]["length"])
        end = int(entry["segments"]["place"][1])
        if end != length:
            raise ValueError(f"episode {i} has {length} frames, its segments end at {end}")


def write_derived_dataset(
    src: LeRobotDataset,
    outputs: list[OutputEpisode],
    out_dir: Path,
    repo_id: str,
    state_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Write ``outputs`` (sorted by source episode, non-overlapping) as a new dataset at ``out_dir``.

    ``state_names`` rebuilds ``observation.state`` from those entries of the source state (e.g. the
    six ``<motor>.pos`` of the real robot's 124-value state) and keeps only the state, the action
    and the videos, so the result has the sim datasets' layout. None copies every feature.

    Returns one record per written episode (source episode, frame range, task).
    """
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; remove it first to redo it")
    features = {k: dict(v) for k, v in src.meta.features.items() if k not in DEFAULT_FEATURES}
    state_index = None
    if state_names is not None:
        source_names = list(features["observation.state"]["names"])
        missing = [n for n in state_names if n not in source_names]
        if missing:
            raise ValueError(f"observation.state has no {missing}")
        state_index = [source_names.index(n) for n in state_names]
        keep = {"observation.state", "action", *src.meta.video_keys}
        features = {k: v for k, v in features.items() if k in keep}
        features["observation.state"]["names"] = list(state_names)
        features["observation.state"]["shape"] = (len(state_names),)
    with_flags = any(o.flags is not None for o in outputs)
    if with_flags:
        if not all(o.flags is not None for o in outputs):
            raise ValueError("either every output episode has flags or none has")
        state = features["observation.state"]
        names = list(state["names"])
        if any(n in names for n in FLAG_NAMES):
            raise ValueError("observation.state already has the flags")
        state["names"] = names + list(FLAG_NAMES)
        state["shape"] = (len(state["names"]),)
    with_stages = any(o.stage is not None for o in outputs)
    if with_stages:
        if not all(o.stage is not None for o in outputs):
            raise ValueError("either every output episode has stages or none has")
        action = features["action"]
        names = list(action["names"])
        if any(n in names for n in STAGE_NAMES):
            raise ValueError("action already has the stages")
        action["names"] = names + list(STAGE_NAMES)
        action["shape"] = (len(action["names"]),)
    video_keys = list(src.meta.video_keys)
    other_keys = [k for k in features if k not in video_keys]
    dst = LeRobotDataset.create(
        repo_id,
        src.fps,
        features,
        root=out_dir,
        robot_type=src.meta.robot_type,
        use_videos=True,
        streaming_encoding=True,
        encoder_drop_on_full=False,  # block instead of dropping frames
    )
    assert src.meta.episodes is not None
    columns = src.hf_dataset.with_format("numpy")
    written = []
    by_source: dict[int, list[OutputEpisode]] = {}
    for o in outputs:
        by_source.setdefault(o.source_episode, []).append(o)
    for episode in sorted(by_source):
        parts = sorted(by_source[episode], key=lambda o: o.start)
        first = int(src.meta.episodes[episode]["dataset_from_index"])
        frames = zip(*(episode_frames(src, episode, key) for key in video_keys), strict=True)
        for frame_index, images in enumerate(frames):
            part = next((o for o in parts if o.start <= frame_index < o.end), None)
            if part is None or any(a <= frame_index < b for a, b in part.drop):
                continue
            row = columns[first + frame_index]
            frame = {key: np.asarray(row[key]) for key in other_keys}
            if state_index is not None:
                frame["observation.state"] = frame["observation.state"][state_index]
            if part.flags is not None:
                frame["observation.state"] = np.concatenate(
                    [frame["observation.state"], np.asarray(part.flags(frame_index), dtype=np.float32)]
                ).astype(np.float32)
            if part.stage is not None:
                one_hot = np.zeros(len(STAGES), dtype=np.float32)
                one_hot[STAGES.index(part.stage(frame_index))] = 1.0
                frame["action"] = np.concatenate([np.asarray(frame["action"], dtype=np.float32), one_hot])
            frame.update(dict(zip(video_keys, images, strict=True)))
            frame["task"] = part.task
            dst.add_frame(frame)
            if frame_index == part.end - 1:
                dst.save_episode()
                written.append(
                    {"source_episode": episode, "frames": [part.start, part.end], "task": part.task}
                )
        logger.info("source episode %d of %d done", episode + 1, len(by_source))
    dst.finalize()
    return written
