#!/usr/bin/env python
"""T3 — LPF cutoff sweep: justify the 8/5/5 Hz production choice.

Recomputes wrist_flex τ_ext under two LPF configurations on the synced
replay datasets and reports free-space noise (RMS / variance) for each.

  Config A (record-time default): velocity=15 Hz, accel=10 Hz, current=15 Hz
  Config B (chosen sweet spot):   velocity= 8 Hz, accel= 5 Hz, current= 5 Hz

Free-space = frames where the arm is NOT in the loaded window (before grasp,
t < LIFT_COMPLETE_S), where τ_ext should be ≈ 0. Lower RMS → better.

Output (Fig 4 source data)
--------------------------
  outputs/t3_cutoff_sweep/cutoff_sweep.csv
    columns: box_label, cutoff_config, joint, free_space_rms_Nm, free_space_var_Nm2, n_frames
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

LIFT_COMPLETE_S  = 8.5   # frames before this are "free space"
MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

CUTOFF_CONFIGS = {
    "15-10-15 (record default)": dict(velocity_filter_cutoff_hz=15.0,
                                       acceleration_filter_cutoff_hz=10.0,
                                       current_filter_cutoff_hz=15.0),
    "8-5-5 (production)":        dict(velocity_filter_cutoff_hz=8.0,
                                       acceleration_filter_cutoff_hz=5.0,
                                       current_filter_cutoff_hz=5.0),
}

LABEL_TO_TRUE_MASS_G = {"1": 1.0, "50": 48.1, "100": 101.6, "200": 202.9}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_id",       default="my_arm_002")
    parser.add_argument("--robot_type",     default="so101_follower")
    parser.add_argument("--dataset_root",
        required=True)
    parser.add_argument("--dataset_repo_id",
        required=True)
    parser.add_argument("--output_dir",     default="outputs/t3_cutoff_sweep")
    parser.add_argument("--joints",         nargs="+", default=["wrist_flex"])
    parser.add_argument("--show_progress",  action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import build_recompute_context, iter_episode_frames

    print(f"Loading dataset …")
    ds = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    names = list(ds.meta.names["observation.state"])
    print(f"  {ds.num_episodes} episodes × {ds.num_frames // ds.num_episodes} frames @ {ds.fps} Hz")

    out_path = out_dir / "cutoff_sweep.csv"
    fields = ["box_label", "true_mass_g", "cutoff_config", "joint",
              "free_space_rms_Nm", "free_space_var_Nm2", "n_frames"]
    rows = []

    for cfg_name, cutoff_kwargs in CUTOFF_CONFIGS.items():
        print(f"\n── Config: {cfg_name} ──────────────────────────────────────────")
        ctx = build_recompute_context(
            robot_id=args.robot_id,
            robot_type=args.robot_type,
            sample_hz=30.0,
            **cutoff_kwargs,
        )

        for ep_idx in range(ds.num_episodes):
            ep_row   = ds.meta.episodes[ep_idx]
            tasks    = ep_row.get("tasks", [])
            task_str = tasks[0] if tasks else ""
            m = re.search(r"w:(\d+)g", task_str)
            if not m:
                continue
            label = m.group(1)
            true_mass = LABEL_TO_TRUE_MASS_G.get(label, 0.0)

            ctx.reset()
            tau_ext_by_joint: dict[str, list[float]] = {j: [] for j in args.joints}

            frame_iter = enumerate(iter_episode_frames(ds, ep_idx))
            if args.show_progress:
                from tqdm.auto import tqdm
                frame_iter = tqdm(frame_iter,
                                  total=int(ep_row["length"]),
                                  desc=f"ep{ep_idx} [{cfg_name[:6]}]")

            for ep_rel_i, (abs_idx, frame) in frame_iter:
                # Use episode-relative index for timestamps (abs_idx is dataset-wide)
                ts = float(frame.get("timestamp", np.array(ep_rel_i / ds.fps)))
                in_free_space = ts < LIFT_COMPLETE_S   # before box is lifted

                out = ctx.step(frame, names, t=ts)
                vel_rad = out["vel_rad"]

                if in_free_space:
                    for joint in args.joints:
                        if joint in MOTOR_NAMES:
                            j_idx = MOTOR_NAMES.index(joint)
                            # L2 tau_ext = tau_motor - G - C - B_calibrated
                            tau_ext_L2 = float(out["tau_motor"][j_idx]
                                               - out["tau_gravity"][j_idx]
                                               - out["tau_coriolis"][j_idx]
                                               - out["tau_friction"][j_idx])
                            tau_ext_by_joint[joint].append(tau_ext_L2)

            for joint in args.joints:
                vals = np.array(tau_ext_by_joint[joint])
                if len(vals) == 0:
                    continue
                rms = float(np.sqrt(np.mean(vals**2)))
                var = float(np.var(vals))
                rows.append({
                    "box_label":        f"w:{label}g",
                    "true_mass_g":      true_mass,
                    "cutoff_config":    cfg_name,
                    "joint":            joint,
                    "free_space_rms_Nm": round(rms, 6),
                    "free_space_var_Nm2": round(var, 8),
                    "n_frames":         len(vals),
                })
                print(f"  ep{ep_idx} w:{label}g  {joint}: RMS={rms:.4f} N·m  var={var:.6f} (n={len(vals)})")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n✅  T3 output: {out_path}")

    # Summary by cutoff config
    print("\n── Summary (median across boxes) ───────────────────────────────────")
    print(f"{'Config':<35} {'Joint':<15} {'RMS_med (N·m)':>14} {'Var_med':>12}")
    print("-" * 78)
    for cfg_name in CUTOFF_CONFIGS:
        for joint in args.joints:
            cfg_rows = [r for r in rows if r["cutoff_config"] == cfg_name and r["joint"] == joint]
            if not cfg_rows:
                continue
            rms_vals = [r["free_space_rms_Nm"] for r in cfg_rows]
            var_vals = [r["free_space_var_Nm2"] for r in cfg_rows]
            print(f"{cfg_name:<35} {joint:<15} {np.median(rms_vals):>14.4f} {np.median(var_vals):>12.6f}")


if __name__ == "__main__":
    main()
