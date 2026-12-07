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
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.robots.so_follower.weight_sort_dataset import (
    SPLIT_PARTS,
    check_entries,
    split_outputs,
    write_derived_dataset,
)

logger = logging.getLogger("split_full_episodes")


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

    src = LeRobotDataset(f"local/run_{run_dir.name}", root=run_dir / source)
    entries = kept_entries(run_dir, generation, source)
    check_entries(src, entries)
    written = write_derived_dataset(
        src, split_outputs(entries), run_dir / output_name, f"local/run_{run_dir.name}_split"
    )
    summary = {
        "source": str(run_dir / source),
        "parts": list(SPLIT_PARTS),
        "dropped": ["to_weigh", "weigh"],
        "episodes": [
            {"source_episode": w["source_episode"], "part": SPLIT_PARTS[i % 2], "frames": w["frames"]}
            for i, w in enumerate(written)
        ],
    }
    (run_dir / f"{output_name}.json").write_text(json.dumps(summary, indent=2))
    logger.info("%s: %d full episodes -> %d episodes", run_dir.name, len(entries), len(written))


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
