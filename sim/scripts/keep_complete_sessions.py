"""Keep only the complete sessions of generate_demos.py runs, so every stack level is equally represented.

A session is complete when every box was picked and placed. In an incomplete one the later (lower)
boxes are missing, which over-represents the upper levels. For each run directory this writes
``<run>/dataset_complete`` with only the episodes of complete sessions, plus
``<run>/dataset_complete.json`` saying which sessions were kept. The original ``<run>/dataset`` is not
modified. Runs without ``generation.json`` (crashed) are skipped.

Run with the conda ``lerobot`` environment (see sim/BREV.md 8.1):

    python sim/scripts/keep_complete_sessions.py outputs/sim_weight_sort/2*/
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes

logger = logging.getLogger("keep_complete_sessions")

PICK_TASK = "Pick up the object"


def place_task(side: str) -> str:
    return f"Place the object in the {side} bin"


def trials_per_session(generation: dict) -> int:
    """Boxes a session was meant to handle (all of them unless --first_trial / --max_trials)."""
    args = generation["args"]
    n = int(generation["layout"]["n_boxes"]) - int(args.get("first_trial") or 0)
    max_trials = args.get("max_trials")
    return n if max_trials in (None, "None") else min(n, int(max_trials))


def saved_episodes(generation: dict) -> list[tuple[int, str]]:
    """(session, expected task) of each saved episode, in dataset order.

    With ``episode_format`` "full" generate_demos.py saves one episode per box that was picked and
    placed. Older runs saved a pick when it succeeded and then the place when it succeeded. Failed
    episodes are dropped (runs made with --keep_failed are refused before this).
    """
    if generation.get("episode_format") == "full":
        return [
            (entry["session"], generation["full_task"])
            for entry in generation["episodes"]
            if entry.get("pick_ok") and entry.get("place_ok")
        ]
    episodes = []
    for entry in generation["episodes"]:
        if entry.get("pick_ok"):
            episodes.append((entry["session"], PICK_TASK))
            if entry.get("place_ok"):
                episodes.append((entry["session"], place_task(entry["side"])))
    return episodes


def complete_sessions(generation: dict) -> set[int]:
    """Sessions in which every planned box was picked and placed."""
    expected = trials_per_session(generation)
    trials: dict[int, list[dict]] = {}
    for entry in generation["episodes"]:
        trials.setdefault(entry["session"], []).append(entry)
    return {
        session
        for session, entries in trials.items()
        if len(entries) == expected and all(e.get("pick_ok") and e.get("place_ok") for e in entries)
    }


def filter_run(run_dir: Path, output_name: str) -> None:
    generation_path = run_dir / "generation.json"
    if not generation_path.exists():
        logger.warning("%s: no generation.json (crashed run), skipped", run_dir)
        return
    generation = json.loads(generation_path.read_text())
    if str(generation["args"].get("keep_failed")) == "True":
        raise ValueError(f"{run_dir}: made with --keep_failed; its failed episodes are not training data")
    out_dir = run_dir / output_name
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; remove it first to redo the filtering")

    dataset = LeRobotDataset(f"local/run_{run_dir.name}", root=run_dir / "dataset")
    expected = saved_episodes(generation)
    if dataset.meta.episodes is None:
        raise ValueError(f"{run_dir}: dataset has no episode metadata")
    tasks = [t[0] for t in dataset.meta.episodes["tasks"]]
    if [task for _, task in expected] != tasks:
        raise ValueError(
            f"{run_dir}: generation.json does not match the dataset's episodes "
            f"({len(expected)} expected, {len(tasks)} in the dataset)"
        )
    keep = complete_sessions(generation)
    delete = [i for i, (session, _) in enumerate(expected) if session not in keep]
    kept = len(expected) - len(delete)
    logger.info(
        "%s: %d of %d sessions complete; keeping %d of %d episodes",
        run_dir.name,
        len(keep),
        int(generation["args"]["sessions"]),
        kept,
        len(expected),
    )
    if kept == 0:
        logger.warning("%s: no complete session, nothing written", run_dir)
        return
    if delete:
        delete_episodes(dataset, delete, output_dir=out_dir, repo_id=f"local/run_{run_dir.name}_complete")
    else:
        shutil.copytree(run_dir / "dataset", out_dir)
    summary = {
        "source": str(run_dir / "dataset"),
        "seed": generation["seed"],
        "git_commit": generation["git_commit"],
        "trials_per_session": trials_per_session(generation),
        "complete_sessions": sorted(keep),
        "deleted_episode_indices": delete,
        "episodes_kept": kept,
    }
    (run_dir / f"{output_name}.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "run_dirs", nargs="+", type=Path, help="outputs/sim_weight_sort/<timestamp> directories"
    )
    parser.add_argument("--output_name", default="dataset_complete")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for run_dir in args.run_dirs:
        filter_run(run_dir, args.output_name)


if __name__ == "__main__":
    main()
