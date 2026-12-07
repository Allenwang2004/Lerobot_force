#!/usr/bin/env python
"""Train and evaluate the light/heavy classifier on real full-episode weight-sorting recordings.

Reads ``weight_sort_episodes.jsonl`` of one or more ``lerobot-record --weight_sort...`` datasets
(each weighing and its session's empty-gripper reference), cross-validates with sessions held out
against the midpoint threshold (src/lerobot/robots/so_follower/weight_classifier.py), then fits on
all episodes and saves the model:

    python scripts/hpi_train_weight_classifier.py --roots ~/datasets/weight_sort_full

    # only the first lift of the weighing
    python scripts/hpi_train_weight_classifier.py --roots ~/datasets/weight_sort_full \\
        --features fz_slef_up_s0 fz_up_s0

    # for a policy that makes its own (one) stroke: cut by the TCP height, first stroke only
    python scripts/hpi_train_weight_classifier.py --roots ~/datasets/weight_sort_full \\
        --segmentation height --features fz_slef_up_s0 fz_slef_down_s0 fz_up_s0 fz_down_s0

Output: outputs/weight_classifier/<timestamp>/ with model.json, cv.json and config.json (inputs,
features, git commit). Use the model only if cv.json shows it beats the threshold.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from lerobot.robots.so_follower.weight_classifier import (
    DEFAULT_FEATURES,
    WeightClassifier,
    cross_validate,
    examples_from_entries,
)
from lerobot.robots.so_follower.weight_sort_episode import load_episode_entries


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
    parser.add_argument("--roots", type=Path, nargs="+", required=True, help="recorded dataset folders")
    parser.add_argument("--features", nargs="+", default=list(DEFAULT_FEATURES))
    parser.add_argument(
        "--segmentation",
        choices=["schedule", "height"],
        default="schedule",
        help="cut the strokes by the program's timetable or by the TCP height (policy-made strokes)",
    )
    parser.add_argument("--l2", type=float, default=1.0, help="ridge penalty (standardized units)")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/weight_classifier"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    names = tuple(args.features)
    xs, ys, groups = [], [], []
    for root in args.roots:
        x, y, g = examples_from_entries(load_episode_entries(root.expanduser()), names, args.segmentation)
        xs.append(x)
        ys.append(y)
        groups.append(np.array([f"{root.name}/{s}" for s in g]))
    x, y, groups = np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)
    logging.info(
        "%d weighings (%d heavy, %d light), %d sessions", len(y), y.sum(), (~y).sum(), len(set(groups))
    )

    cv = cross_validate(x, y, groups, names, l2=args.l2, segmentation=args.segmentation)
    logging.info(
        "%s: classifier %.3f, threshold on %s %.3f (n = %d)",
        cv["scheme"],
        cv["classifier_accuracy"],
        cv["baseline_feature"],
        cv["threshold_accuracy"],
        cv["n"],
    )

    out = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    WeightClassifier(feature_names=names, segmentation=args.segmentation, l2=args.l2).fit(x, y).save(
        out / "model.json"
    )
    (out / "cv.json").write_text(json.dumps(cv, indent=2))
    (out / "config.json").write_text(
        json.dumps(
            {
                "roots": [str(r) for r in args.roots],
                "features": list(names),
                "segmentation": args.segmentation,
                "l2": args.l2,
                "n": int(len(y)),
                "n_heavy": int(y.sum()),
                "sessions": sorted(set(groups.tolist())),
                "git_commit": _git_commit(),
            },
            indent=2,
        )
    )
    logging.info("saved %s", out)


if __name__ == "__main__":
    main()
