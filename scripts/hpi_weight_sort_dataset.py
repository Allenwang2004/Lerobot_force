#!/usr/bin/env python
"""Build the training datasets from a real full-episode weight-sorting recording.

The recording comes from ``lerobot-record --weight_sort.pose_file=...`` (one "Sort the object by
weight" episode per box; ``weight_sort_episodes.jsonl`` in the dataset folder holds the segments
and masses). Two outputs (docs/project/TODO_weight_sorting.md), with only the state, the action and
the videos; split's observation.state is the six joint positions (as the sim data), flags' adds the
shoulder_lift / elbow_flex velocities and the (weighed, is_heavy) flags (as the B1 rollout), and its
action the one-hot stage (pick, to_weigh, weigh_rest / up / top / down, place) after the six joint
targets; train it with --policy.relative_exclude_joints='["gripper", "stage"]':

    # method A: pick / place episodes (move to the weigh pose and weighing dropped)
    python scripts/hpi_weight_sort_dataset.py split --root ~/datasets/weight_sort_full \\
        --output ~/datasets/weight_sort_split --repo_id <hf user>/weight_sort_split

    # method B1: full episodes; weighed flips where the last down move of the weighing ends
    python scripts/hpi_weight_sort_dataset.py flags --root ~/datasets/weight_sort_full \\
        --output ~/datasets/weight_sort_full_flags --repo_id <hf user>/weight_sort_full_flags

    # B1 with one weighing stroke and 1 s of rest before it (strokes 2..n and the end of the 2.5 s
    # rest cut out; the arm is at the weigh pose at every cut)
    python scripts/hpi_weight_sort_dataset.py flags --keep_strokes 1 --pre_stroke_hold_s 1.0 \\
        --root ~/datasets/weight_sort_full \\
        --output ~/datasets/weight_sort_full_flags_1stroke --repo_id <hf user>/weight_sort_full_flags_1stroke

Add ``--push`` to upload the result as a private dataset. The source is not modified; a summary
``<output>.json`` is written next to the output folder.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.robots.so_follower.leader_alignment import SO_MOTORS
from lerobot.robots.so_follower.weight_sort_dataset import (
    check_entries,
    flag_outputs,
    split_outputs,
    write_derived_dataset,
)
from lerobot.robots.so_follower.weight_sort_episode import (
    EPISODES_FILE,
    FULL_TASK,
    VELOCITY_NAMES,
    load_episode_entries,
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=["split", "flags"])
    parser.add_argument("--root", type=Path, required=True, help="local folder of the full-episode recording")
    parser.add_argument("--source_repo_id", default="local/weight_sort_full")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo_id", required=True, help="repo id of the new dataset")
    parser.add_argument("--push", action="store_true", help="upload as a private dataset")
    parser.add_argument(
        "--pre_stroke_hold_s",
        type=float,
        default=None,
        help="flags only: keep this much of the rest at the weigh pose before the first stroke (e.g. 1.0)",
    )
    parser.add_argument(
        "--keep_strokes",
        type=int,
        default=None,
        help="flags only: keep this many weighing strokes (e.g. 1), cut out the rest",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    root = args.root.expanduser()
    if not (root / EPISODES_FILE).exists():
        raise FileNotFoundError(f"{root / EPISODES_FILE} missing: not a --weight_sort recording")
    entries = sorted(
        (e for e in load_episode_entries(root) if e["kind"] == "episode"), key=lambda e: e["episode_index"]
    )
    if [e["episode_index"] for e in entries] != list(range(len(entries))):
        raise ValueError(f"{EPISODES_FILE}: episode indices are not 0..{len(entries) - 1}")
    src = LeRobotDataset(args.source_repo_id, root=root)
    check_entries(src, entries)

    if args.kind == "split" and (args.keep_strokes is not None or args.pre_stroke_hold_s is not None):
        raise ValueError(
            "--keep_strokes / --pre_stroke_hold_s only apply to flags (split drops the weighing)"
        )
    if args.kind == "split":
        outputs = split_outputs(entries)
    else:
        outputs = flag_outputs(entries, FULL_TASK, args.keep_strokes, args.pre_stroke_hold_s)
    out_dir = args.output.expanduser()
    # N1.7 takes the first 6 state values as the joint positions (relative actions), so the
    # 124-value recorded state is reduced to the positions (+ the stroke joints' velocities for B1,
    # as WeighFlagsObservationStep builds it in the rollout). The recording keeps everything: the
    # classifier and the force analysis read it there.
    state_names = [f"{m}.pos" for m in SO_MOTORS]
    if args.kind == "flags":
        state_names += list(VELOCITY_NAMES)
    written = write_derived_dataset(src, outputs, out_dir, args.repo_id, state_names=state_names)
    summary = {
        "kind": args.kind,
        "keep_strokes": args.keep_strokes,
        "pre_stroke_hold_s": args.pre_stroke_hold_s,
        "state_names": state_names,
        "source": str(root),
        "git_commit": _git_commit(),
        "episodes": written,
        "heavy": sum(bool(e["is_heavy"]) for e in entries),
        "light": sum(not e["is_heavy"] for e in entries),
    }
    out_dir.with_name(out_dir.name + ".json").write_text(json.dumps(summary, indent=2))
    logging.info("%d full episodes -> %d episodes in %s", len(entries), len(written), out_dir)
    if args.push:
        LeRobotDataset(args.repo_id, root=out_dir).push_to_hub(private=True)


if __name__ == "__main__":
    main()
