"""Cut the full "Sort the object by weight" episodes of generate_demos.py runs into separate pick and
place episodes, as the real robot's split recording has them.

Each full episode (one box) becomes:
  - "Pick up the object": the pick part (start -> lifted),
  - "Place the object in the left/right bin": the place part (weighing pose, after the weighing -> end).
The program move to the weighing pose and the weighing strokes are left out (the real robot's place
session also starts at the weighing pose). Frame ranges come from ``segments`` in generation.json.

Reads ``<run>/dataset_complete`` (keep_complete_sessions.py; run that first) and writes
``<run>/dataset_split`` plus ``<run>/dataset_split.json``. Videos are decoded and encoded again,
so this takes a while. Run with the conda ``lerobot`` environment (see sim/BREV.md 8.1):

    python sim/scripts/split_full_episodes.py outputs/sim_weight_sort/2*/
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np

from lerobot.datasets import LeRobotDataset
from lerobot.utils.constants import DEFAULT_FEATURES

logger = logging.getLogger("split_full_episodes")

PARTS = ("pick", "place")  # kept, in this order; "to_weigh" and "weigh" are dropped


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


def kept_entries(run_dir: Path, generation: dict, source: str) -> list[dict]:
    """generation.json entries of the episodes in ``<run>/<source>``, in dataset order."""
    saved = [e for e in generation["episodes"] if e.get("pick_ok") and e.get("place_ok")]
    summary_path = run_dir / f"{source}.json"
    if not summary_path.exists():
        return saved
    sessions = set(json.loads(summary_path.read_text())["complete_sessions"])
    return [e for e in saved if e["session"] in sessions]


def split_run(run_dir: Path, source: str, output_name: str) -> None:
    generation_path = run_dir / "generation.json"
    if not generation_path.exists() or not (run_dir / source).exists():
        logger.warning("%s: no generation.json or %s, skipped", run_dir, source)
        return
    generation = json.loads(generation_path.read_text())
    if generation.get("episode_format") != "full":
        raise ValueError(f"{run_dir}: not a full-episode run (episode_format missing)")
    out_dir = run_dir / output_name
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; remove it first to redo the split")

    src = LeRobotDataset(f"local/run_{run_dir.name}", root=run_dir / source)
    entries = kept_entries(run_dir, generation, source)
    if src.meta.episodes is None or len(entries) != src.meta.total_episodes:
        raise ValueError(
            f"{run_dir}: {len(entries)} entries in generation.json, {src.meta.total_episodes} episodes"
        )
    for i, entry in enumerate(entries):
        length = int(src.meta.episodes[i]["length"])
        if entry["segments"]["place"][1] != length:
            raise ValueError(
                f"{run_dir}: episode {i} has {length} frames, segments end at {entry['segments']['place'][1]}"
            )

    features = {k: v for k, v in src.meta.features.items() if k not in DEFAULT_FEATURES}
    video_keys = list(src.meta.video_keys)
    other_keys = [k for k in features if k not in video_keys]
    dst = LeRobotDataset.create(
        f"local/run_{run_dir.name}_split",
        src.fps,
        features,
        root=out_dir,
        robot_type=src.meta.robot_type,
        use_videos=True,
        streaming_encoding=True,
        encoder_drop_on_full=False,  # block instead of dropping frames
    )
    columns = src.hf_dataset.with_format("numpy")
    written = []
    for i, entry in enumerate(entries):
        first = int(src.meta.episodes[i]["dataset_from_index"])
        frames = zip(*(episode_frames(src, i, key) for key in video_keys), strict=True)
        bounds = {part: entry["segments"][part] for part in PARTS}
        for frame_index, images in enumerate(frames):
            part = next((p for p in PARTS if bounds[p][0] <= frame_index < bounds[p][1]), None)
            if part is not None:
                row = columns[first + frame_index]
                frame = {key: np.asarray(row[key]) for key in other_keys}
                frame.update(dict(zip(video_keys, images, strict=True)))
                frame["task"] = entry["split_tasks"][part]
                dst.add_frame(frame)
                if frame_index == bounds[part][1] - 1:
                    dst.save_episode()
                    written.append({"source_episode": i, "part": part, "frames": bounds[part]})
        logger.info("%s: episode %d of %d split", run_dir.name, i + 1, len(entries))
    dst.finalize()
    summary = {
        "source": str(run_dir / source),
        "parts": list(PARTS),
        "dropped": ["to_weigh", "weigh"],
        "episodes": written,
    }
    (run_dir / f"{output_name}.json").write_text(json.dumps(summary, indent=2))
    logger.info("%s: %d full episodes -> %d episodes", run_dir.name, len(entries), dst.meta.total_episodes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "run_dirs", nargs="+", type=Path, help="outputs/sim_weight_sort/<timestamp> directories"
    )
    parser.add_argument("--source", default="dataset_complete", help="dataset folder in each run to split")
    parser.add_argument("--output_name", default="dataset_split")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for run_dir in args.run_dirs:
        split_run(run_dir, args.source, args.output_name)


if __name__ == "__main__":
    main()
