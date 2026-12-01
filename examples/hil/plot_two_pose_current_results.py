#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Plot post-run results from `so_arm_replay_two_pose_current.py` CSV files.

This utility generates one figure per metric set (suffix), with one line per motor.

Examples:
    python examples/hil/plot_two_pose_current_results.py \
      --csv_path so_arm_replay_two_pose_current_20260417_104355.csv

    python examples/hil/plot_two_pose_current_results.py \
      --csv_path so_arm_replay_two_pose_current_20260417_104355.csv \
      --output_dir plots --show=false
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


# Default plot sets requested for post-run review.
DEFAULT_SUFFIXES = [
    "current_raw",
    "signed_current_raw",
    "current_ma",
    "signed_current_ma",
    "torque_mNm",
    "signed_torque_mNm",
    "signed_cal_torque_mNm",
]

PLOT_TITLES = {
    "current_raw": "Raw Current",
    "signed_current_raw": "Raw Current Signed",
    "current_ma": "Current (mA)",
    "signed_current_ma": "Current (mA) Signed",
    "torque_mNm": "Torque (mNm)",
    "signed_torque_mNm": "Torque (mNm) Signed",
    "signed_cal_torque_mNm": "Calibration Torque (mNm) Signed",
}


def _parse_bool(text: str) -> bool:
    text = text.strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {text}")


def _to_float(cell: str) -> float:
    try:
        return float(cell)
    except (TypeError, ValueError):
        return float("nan")


def _discover_groups(headers: list[str], suffixes: list[str]) -> dict[str, dict[str, str]]:
    """Return suffix -> {motor_name -> full_column_name}."""
    groups: dict[str, dict[str, str]] = {}

    for suffix in suffixes:
        suffix_token = f"_{suffix}"
        matches = [h for h in headers if h.endswith(suffix_token)]
        if not matches:
            continue

        mapping: dict[str, str] = {}
        for col in matches:
            motor = col[: -len(suffix_token)]
            if not motor:
                continue
            mapping[motor] = col

        if mapping:
            groups[suffix] = mapping

    return groups


def _sanitize_filename(name: str) -> str:
    out = []
    for ch in name:
        if ch.isalnum() or ch in {"-", "_", "."}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot post-run two-pose replay CSV results.")
    parser.add_argument("--csv_path", type=Path, required=True, help="Path to replay CSV file.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for output PNG files (default: <csv_stem>_plots).",
    )
    parser.add_argument("--show", type=_parse_bool, default=True, help="Display figures interactively.")
    parser.add_argument("--dpi", type=int, default=140, help="Saved figure DPI.")
    parser.add_argument(
        "--include_suffixes",
        type=str,
        default=",".join(DEFAULT_SUFFIXES),
        help=(
            "Comma-separated metric suffixes to plot. "
            "Default: current_raw,signed_current_raw,current_ma,signed_current_ma,"
            "torque_mNm,signed_torque_mNm,signed_cal_torque_mNm"
        ),
    )
    args = parser.parse_args()

    csv_path = args.csv_path
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    output_dir = args.output_dir or (csv_path.parent / f"{csv_path.stem}_plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"CSV has no data rows: {csv_path}")
    if "time_s" not in headers:
        raise RuntimeError("CSV is missing required column: time_s")

    suffixes = [s.strip() for s in args.include_suffixes.split(",") if s.strip()]
    groups = _discover_groups(headers, suffixes)
    if not groups:
        raise RuntimeError("No plottable per-motor metric groups found in CSV columns.")

    time_s = [_to_float(r.get("time_s", "")) for r in rows]
    phase = [r.get("phase", "") for r in rows]

    saved_files: list[Path] = []

    for suffix in suffixes:
        if suffix not in groups:
            print(f"Skipping '{suffix}' (not found in CSV columns).")
            continue
        mapping = groups[suffix]
        if not mapping:
            continue

        fig, ax = plt.subplots(figsize=(12, 5))

        plotted_any = False
        for motor in sorted(mapping):
            col = mapping[motor]
            values = [_to_float(r.get(col, "")) for r in rows]
            if all(math.isnan(v) for v in values):
                continue
            ax.plot(time_s, values, linewidth=1.8, label=motor)
            plotted_any = True

        if not plotted_any:
            plt.close(fig)
            continue

        phase_labels = sorted({p for p in phase if p})
        phase_text = ", ".join(phase_labels) if phase_labels else "n/a"
        title = PLOT_TITLES.get(suffix, suffix)
        ax.set_title(f"{title} (phases: {phase_text})")
        ax.set_xlabel("time_s")
        ax.set_ylabel(suffix)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=9)
        fig.tight_layout()

        out_name = _sanitize_filename(f"{csv_path.stem}__{suffix}.png")
        out_path = output_dir / out_name
        fig.savefig(out_path, dpi=args.dpi)
        saved_files.append(out_path)

    if args.show:
        plt.show(block=True)
    else:
        plt.close("all")

    print(f"Saved {len(saved_files)} plot(s) to: {output_dir}")
    for p in saved_files:
        print(f"- {p}")


if __name__ == "__main__":
    main()
