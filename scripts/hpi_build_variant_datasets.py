#!/usr/bin/env python
"""T4 — Re-baselined variant dataset builder (V0, V2, V3).

Reads the aggregated standard dataset, recomputes τ_ext offline at the
fixed fair-comparison config (30 Hz / 8-5-5 Hz), and writes one LeRobot
dataset per experiment variant.

Variants
--------
  V0: [6×pos]               shape (6,)   — ACT baseline (no HPI)
  V2: [6×pos, 9×HPI]        shape (15,)  — pos + Cartesian HPI at L2
  V3: [6×pos, 9×HPI]        shape (15,)  — pos + Cartesian HPI at L0

Fair-comparison principle: the stored estimated/*, model/*, tcp/*, hpi/*
columns are NEVER read. All signals recomputed from raw motor observations.

Usage
-----
# Step 1: aggregate standard source datasets (run once)
lerobot-aggregate-datasets \\
    --src_repo_ids="[ecappiell/hpi_boxes_w1g, ecappiell/hpi_boxes_w50g, \\
                     ecappiell/hpi_boxes_w100g, ecappiell/hpi_boxes_w200g]" \\
    --src_roots="[/home/ecappiell/datasets/hpi_experiment/hpi_boxes_w1g, ...]" \\
    --dst_repo_id=ecappiell/hpi_boxes_standard \\
    --dst_root=/home/ecappiell/datasets/hpi_experiment/hpi_boxes_standard

# Step 2: build variants
conda run -n lerobot python scripts/hpi_build_variant_datasets.py \\
    --robot_id my_arm_002 \\
    --src_root /home/ecappiell/datasets/hpi_experiment/hpi_boxes_standard \\
    --variants V0 V2 V3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

VARIANT_DIM = {"V0": 6, "V1": 12, "V2": 15, "V3": 15}
VARIANT_LEVEL = {"V0": None, "V1": "L2", "V2": "L2", "V3": "L0"}

POS_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]
HPI_NAMES = [
    "hpi/gripper/tau_ext", "hpi/gripper/q", "hpi/gripper/dq",
    "tcp/wrench/fx", "tcp/wrench/fy", "tcp/wrench/fz",
    "tcp/wrench/tx", "tcp/wrench/ty", "tcp/wrench/tz",
]
TAU_EXT_NAMES = [f"{m}.tau_ext" for m in MOTOR_NAMES]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_id",    default="my_arm_002")
    parser.add_argument("--robot_type",  default="so101_follower")
    parser.add_argument("--src_root",
        default="/home/ecappiell/datasets/hpi_experiment/hpi_boxes_standard")
    parser.add_argument("--src_repo_id", default="ecappiell/hpi_boxes_standard")
    parser.add_argument("--variants_root",
        default="/home/ecappiell/datasets/hpi_experiment/variants")
    parser.add_argument("--variants",    nargs="+", default=["V0", "V2", "V3"])
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import (
        build_recompute_context, iter_episode_frames,
        build_variant_state, build_pinocchio_context,
    )

    print(f"Loading source dataset …")
    src = LeRobotDataset(args.src_repo_id,
                         root=Path(args.src_root).expanduser().resolve())
    names = list(src.meta.names["observation.state"])
    print(f"  {src.num_episodes} episodes  ·  {src.num_frames} frames  ·  {src.fps} Hz")

    # ── Shared recompute context (8/5/5 Hz) ──────────────────────────────────
    print("Building recompute context (LPF 8/5/5 Hz, Pinocchio) …")
    ctx = build_recompute_context(
        robot_id=args.robot_id,
        robot_type=args.robot_type,
        sample_hz=30.0,
        velocity_filter_cutoff_hz=8.0,
        current_filter_cutoff_hz=5.0,
        acceleration_filter_cutoff_hz=5.0,
    )
    pin_ctx = build_pinocchio_context(robot_type=args.robot_type)
    print("  Ready.")

    for variant in args.variants:
        if variant not in VARIANT_DIM:
            print(f"Unknown variant {variant!r}, skipping")
            continue

        level  = VARIANT_LEVEL[variant]
        dim    = VARIANT_DIM[variant]
        dst_root = (Path(args.variants_root).expanduser().resolve() / variant)

        if args.skip_existing and dst_root.exists():
            print(f"\n{variant}: already exists at {dst_root}, skipping.")
            continue

        print(f"\n── Building variant {variant} (dim={dim}, level={level}) ──────")

        # State feature names for this variant
        if variant == "V0":
            state_names = POS_NAMES
        elif variant == "V1":
            state_names = POS_NAMES + TAU_EXT_NAMES
        else:   # V2, V3
            state_names = POS_NAMES + HPI_NAMES

        # Build new features dict — keep only action, images, and the new state
        new_features = {
            k: v for k, v in src.meta.features.items()
            if k == "action" or k.startswith("observation.images")
        }
        new_features["observation.state"] = {
            "dtype": "float32",
            "shape": [dim],
            "names": state_names,
        }

        # Create destination dataset (LeRobotDataset.create requires dir to NOT exist)
        dst_root.parent.mkdir(parents=True, exist_ok=True)
        dst = LeRobotDataset.create(
            repo_id=f"ecappiell/hpi_boxes_{variant}",
            fps=src.fps,
            features=new_features,
            root=dst_root,
            robot_type="so101_follower",
            use_videos=True,
            streaming_encoding=True,   # encode video frames in real-time; save_episode() is instant
            encoder_threads=4,
        )

        # ── Frame-by-frame copy with recomputed state ─────────────────────────
        from lerobot.datasets import VideoEncodingManager

        import time as _time
        _t0 = _time.perf_counter()
        _encoding_ctx = VideoEncodingManager(dst).__enter__()
        for ep_idx in range(src.num_episodes):
            ep_row = src.meta.episodes[ep_idx]
            tasks  = ep_row.get("tasks", [])
            task   = tasks[0] if tasks else "unknown"
            n_frames_ep = int(ep_row["length"])
            elapsed = _time.perf_counter() - _t0
            rate = ep_idx / max(elapsed, 1e-3)
            eta  = (src.num_episodes - ep_idx) / max(rate, 1e-3)
            print(
                f"  [{variant}] ep {ep_idx+1:3d}/{src.num_episodes}"
                f"  {task[:35]:<35}"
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
                    # Level-specific tau_ext (no inertial term — quasi-static)
                    tau_motor   = out["tau_motor"]
                    tau_gravity = out["tau_gravity"]
                    tau_coriolis = out["tau_coriolis"]
                    tau_friction = out["tau_friction"]
                    if level == "L0":
                        tau_ext = tau_motor - tau_gravity
                    else:  # L2
                        tau_ext = tau_motor - tau_gravity - tau_coriolis - tau_friction

                new_state = build_variant_state(
                    raw_frame, names, variant, tau_ext, pin_ctx
                )

                frame_out = {
                    "task":              task,
                    "observation.state": new_state.astype(np.float32),
                    "action":            raw_frame["action"],
                }
                # Copy camera frames: dataset returns CHW float32 [0,1]; writer needs HWC uint8
                for cam_key in ["observation.images.top", "observation.images.corner"]:
                    if cam_key in raw_frame:
                        img = np.asarray(raw_frame[cam_key], dtype=np.float32)
                        if img.ndim == 3 and img.shape[0] in (1, 3, 4):
                            img = np.transpose(img, (1, 2, 0))   # CHW → HWC
                        frame_out[cam_key] = (img * 255).astype(np.uint8)

                dst.add_frame(frame_out)

            dst.save_episode()   # instant with streaming_encoding=True

        _encoding_ctx.__exit__(None, None, None)
        dst.finalize()
        print(f"  ✅ {variant} → {dst_root}  "
              f"({dst.num_episodes} ep, {dst.num_frames} frames)")
        print(f"     state shape: {dst.meta.features['observation.state']['shape']}")
        print(f"     state names: {dst.meta.names['observation.state'][:4]} … "
              f"(+{len(dst.meta.names['observation.state'])-4} more)")

    print("\n✅  All variants built.")


if __name__ == "__main__":
    main()
