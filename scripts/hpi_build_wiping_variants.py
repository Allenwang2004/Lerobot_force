#!/usr/bin/env python
"""T7 — Wiping variant dataset builder (V0, V1, V2, V3, V4).

Reads the hpi_wiping source dataset and recomputes τ_ext offline at the
wiping fair-comparison config (30 Hz / 8-8-5 Hz), then writes one LeRobot
dataset per experiment variant.

Wiping LPF cutoffs (differ from boxes 8-5-5 Hz):
  velocity = 8 Hz  ·  acceleration = 8 Hz  ·  current = 5 Hz

Variants
--------
  V0: [6×pos]               shape (6,)   — ACT/pi0 baseline (no HPI)
  V1: [6×pos, 6×τ_ext]      shape (12,)  — pos + joint torque at L2
  V2: [6×pos, 9×HPI]        shape (15,)  — pos + Cartesian HPI at L2
  V3: [6×pos, 9×HPI]        shape (15,)  — pos + Cartesian HPI at L0
  V4: [6×pos, 9×HPI]        shape (15,)  — like V2, wrench in gripper_frame_link axes

Fair-comparison principle: the stored estimated/*, model/*, tcp/*, hpi/*
columns are NEVER read. All signals recomputed from raw motor observations.

Usage
-----
conda run -n lerobot python scripts/hpi_build_wiping_variants.py \\
    --robot_id my_arm_002 \\
    --src_root ~/datasets/hpi_experiment/wiping \\
    --variants V0 V1 V2 V3
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

VARIANT_DIM   = {"V0": 6, "V1": 12, "V2": 15, "V3": 15, "V4": 15}
VARIANT_LEVEL = {"V0": None, "V1": "L2", "V2": "L2", "V3": "L0", "V4": "L2"}

POS_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]
HPI_NAMES = [
    "hpi/gripper/tau_ext", "hpi/gripper/q", "hpi/gripper/dq",
    "tcp/wrench/fx", "tcp/wrench/fy", "tcp/wrench/fz",
    "tcp/wrench/tx", "tcp/wrench/ty", "tcp/wrench/tz",
]
HPI_LOCAL_NAMES = [
    "hpi/gripper/tau_ext", "hpi/gripper/q", "hpi/gripper/dq",
    "tcp/wrench_local/fx", "tcp/wrench_local/fy", "tcp/wrench_local/fz",
    "tcp/wrench_local/tx", "tcp/wrench_local/ty", "tcp/wrench_local/tz",
]
TAU_EXT_NAMES = [f"{m}.tau_ext" for m in MOTOR_NAMES]


def split_task_tags(task: str, tag_keys: list[str]) -> tuple[str, dict[str, str]]:
    """Remove ``key:value`` tags (for keys in ``tag_keys``) from a task string.

    Returns the cleaned instruction and the removed tags, e.g.
    "Wipe the marks off the whiteboard ang:30 col:blue", ["ang", "col"]
    -> ("Wipe the marks off the whiteboard", {"ang": "30", "col": "blue"}).
    """
    tags: dict[str, str] = {}
    for key in tag_keys:
        pattern = rf"(?:^|\s+){re.escape(key)}:(\S+)"
        match = re.search(pattern, task)
        if match:
            tags[key] = match.group(1)
            task = re.sub(pattern, "", task, count=1)
    return task.strip(), tags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_id",    default="my_arm_002")
    parser.add_argument("--robot_type",  default="so101_follower")
    parser.add_argument("--src_root",
        default="/home/ecappiell/datasets/hpi_experiment/wiping")
    parser.add_argument("--src_repo_id", default="ecappiell/hpi_wiping")
    parser.add_argument("--variants_root",
        default="/home/ecappiell/datasets/hpi_experiment/wiping_variants")
    parser.add_argument("--variants",    nargs="+", default=["V0", "V1", "V2", "V3"])
    parser.add_argument("--dst_repo_id_prefix", default=None,
        help="output repo_id is <prefix>_<variant>; default: --src_repo_id")
    parser.add_argument("--strip_task_tags", nargs="*", default=[],
        help="tag keys to remove from task strings (e.g. ang col); the removed values "
             "are written to <variants_root>/conditions.csv. Default: keep tasks as-is")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import (
        build_recompute_context, iter_episode_frames,
        build_variant_state, build_pinocchio_context, variant_tau_ext,
    )

    print("Loading source dataset …")
    src = LeRobotDataset(args.src_repo_id,
                         root=Path(args.src_root).expanduser().resolve())
    names = list(src.meta.names["observation.state"])
    print(f"  {src.num_episodes} episodes  ·  {src.num_frames} frames  ·  {src.fps} Hz")

    # ── Shared recompute context — wiping cutoffs: 8/8/5 Hz ─────────────────
    print("Building recompute context (LPF 8/8/5 Hz, Pinocchio) …")
    ctx = build_recompute_context(
        robot_id=args.robot_id,
        robot_type=args.robot_type,
        sample_hz=30.0,
        velocity_filter_cutoff_hz=8.0,
        acceleration_filter_cutoff_hz=8.0,   # wiping: 8 Hz (boxes used 5 Hz)
        current_filter_cutoff_hz=5.0,
    )
    pin_ctx = build_pinocchio_context(robot_type=args.robot_type)
    print("  Ready.")

    # Per-episode task (optionally with condition tags stripped) and conditions table.
    episode_tasks: list[str] = []
    condition_rows: list[dict[str, str]] = []
    for ep_idx in range(src.num_episodes):
        tasks = src.meta.episodes[ep_idx].get("tasks", [])
        original = tasks[0] if tasks else "unknown"
        cleaned, tags = split_task_tags(original, args.strip_task_tags)
        episode_tasks.append(cleaned)
        condition_rows.append({"episode_index": str(ep_idx), "task_original": original,
                               "task": cleaned, **{k: tags.get(k, "") for k in args.strip_task_tags}})
    if args.strip_task_tags:
        variants_root = Path(args.variants_root).expanduser().resolve()
        variants_root.mkdir(parents=True, exist_ok=True)
        conditions_path = variants_root / "conditions.csv"
        with open(conditions_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(condition_rows[0]))
            writer.writeheader()
            writer.writerows(condition_rows)
        print(f"  Stripped tags {args.strip_task_tags}; conditions -> {conditions_path}")
        print(f"  Instructions after stripping: {sorted(set(episode_tasks))}")

    for variant in args.variants:
        if variant not in VARIANT_DIM:
            print(f"Unknown variant {variant!r}, skipping")
            continue

        level    = VARIANT_LEVEL[variant]
        dim      = VARIANT_DIM[variant]
        dst_root = (Path(args.variants_root).expanduser().resolve() / variant)

        if args.skip_existing and dst_root.exists():
            print(f"\n{variant}: already exists at {dst_root}, skipping.")
            continue

        print(f"\n── Building variant {variant} (dim={dim}, level={level}) ──────")

        if variant == "V0":
            state_names = POS_NAMES
        elif variant == "V1":
            state_names = POS_NAMES + TAU_EXT_NAMES
        elif variant == "V4":
            state_names = POS_NAMES + HPI_LOCAL_NAMES
        else:   # V2, V3
            state_names = POS_NAMES + HPI_NAMES

        new_features = {
            k: v for k, v in src.meta.features.items()
            if k == "action" or k.startswith("observation.images")
        }
        new_features["observation.state"] = {
            "dtype": "float32",
            "shape": [dim],
            "names": state_names,
        }

        dst_root.parent.mkdir(parents=True, exist_ok=True)
        dst = LeRobotDataset.create(
            repo_id=f"{args.dst_repo_id_prefix or args.src_repo_id}_{variant}",
            fps=src.fps,
            features=new_features,
            root=dst_root,
            robot_type="so101_follower",
            use_videos=True,
            streaming_encoding=True,
            encoder_threads=4,
        )

        from lerobot.datasets import VideoEncodingManager
        import time as _time

        _t0 = _time.perf_counter()
        _encoding_ctx = VideoEncodingManager(dst).__enter__()

        for ep_idx in range(src.num_episodes):
            task   = episode_tasks[ep_idx]
            elapsed = _time.perf_counter() - _t0
            rate    = ep_idx / max(elapsed, 1e-3)
            eta     = (src.num_episodes - ep_idx) / max(rate, 1e-3)
            print(
                f"  [{variant}] ep {ep_idx+1:3d}/{src.num_episodes}"
                f"  {task[:38]:<38}"
                f"  elapsed={elapsed:5.0f}s  ETA={eta:5.0f}s",
                flush=True,
            )

            ctx.reset()
            for ep_rel_i, (abs_idx, raw_frame) in enumerate(iter_episode_frames(src, ep_idx)):
                t = float(raw_frame.get("timestamp", np.array(ep_rel_i / src.fps)))
                out = ctx.step(raw_frame, names, t=t)

                if level is None:
                    tau_ext = None
                else:
                    tau_ext = variant_tau_ext(
                        out["tau_motor"], out["tau_gravity"], out["tau_coriolis"], out["tau_friction"], level
                    )

                new_state = build_variant_state(
                    raw_frame, names, variant, tau_ext, pin_ctx
                )

                frame_out = {
                    "task":              task,
                    "observation.state": new_state.astype(np.float32),
                    "action":            raw_frame["action"],
                }
                for cam_key in ["observation.images.top", "observation.images.corner"]:
                    if cam_key in raw_frame:
                        img = np.asarray(raw_frame[cam_key], dtype=np.float32)
                        if img.ndim == 3 and img.shape[0] in (1, 3, 4):
                            img = np.transpose(img, (1, 2, 0))   # CHW → HWC
                        frame_out[cam_key] = (img * 255).astype(np.uint8)

                dst.add_frame(frame_out)

            dst.save_episode()

        _encoding_ctx.__exit__(None, None, None)
        dst.finalize()
        print(f"  ✅ {variant} → {dst_root}  "
              f"({dst.num_episodes} ep, {dst.num_frames} frames)")
        print(f"     state shape : {dst.meta.features['observation.state']['shape']}")
        print(f"     state names : {dst.meta.names['observation.state'][:4]} … "
              f"(+{len(dst.meta.names['observation.state'])-4} more)")

    print("\n✅  All wiping variants built.")
    print(f"   Root: {Path(args.variants_root).expanduser().resolve()}")


if __name__ == "__main__":
    main()
