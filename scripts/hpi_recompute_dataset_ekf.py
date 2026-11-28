#!/usr/bin/env python
"""Rebuild a recorded HPI dataset's derived signals with the new DOB EKF estimator.

Takes a v3.0 LeRobotDataset recorded with the old (LPF) pipeline and produces a NEW
dataset where the ``filtered/``, ``model/``, ``estimated/`` state columns, the
``tcp/wrench/*`` columns and the 9-dim ``observation.hpi`` vector are recomputed
from the RAW motor signals ({m}.pos, .vel_hw, .current_raw, .load_raw) through the
4-state disturbance-observer EKF (x = [q, dq, tau_motor, tau_ext]).

Raw columns, actions, videos and timestamps are copied unchanged. Per-episode stats
(episodes parquet) and the global meta/stats.json are recomputed for the modified
features so downstream normalization stays correct.

Usage:
    PYTHONPATH=$(pwd)/src conda run -n lerobot python scripts/hpi_recompute_dataset_ekf.py \
        --src_root  ~/datasets/hpi_experiment/hpi_boxes_standard \
        --dst_root  ~/datasets/hpi_experiment/hpi_boxes_standard_ekf \
        --robot_id  my_arm_002
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# state-vector columns rewritten per motor (9 each)
DERIVED_SUFFIXES = [
    "filtered/vel_rad", "filtered/current",
    "estimated/tau_ext",
    "model/tau_motor", "model/tau_gravity", "model/tau_friction",
    "model/tau_coriolis", "model/tau_inertial", "model/tau_model",
]
WRENCH_KEYS = ["tcp/wrench/fx", "tcp/wrench/fy", "tcp/wrench/fz",
               "tcp/wrench/tx", "tcp/wrench/ty", "tcp/wrench/tz"]
HPI_KEYS = ["hpi/gripper/tau_ext", "hpi/gripper/q", "hpi/gripper/dq"] + WRENCH_KEYS


def _stats_for(arr: np.ndarray) -> dict[str, np.ndarray]:
    q = np.quantile(arr, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    return {
        "min": arr.min(axis=0), "max": arr.max(axis=0),
        "mean": arr.mean(axis=0), "std": arr.std(axis=0),
        "count": np.array([len(arr)]),
        "q01": q[0], "q10": q[1], "q50": q[2], "q90": q[3], "q99": q[4],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src_root", required=True)
    p.add_argument("--dst_root", required=True)
    p.add_argument("--robot_id", default="my_arm_002")
    p.add_argument("--robot_type", default="so101_follower")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    src = Path(args.src_root).expanduser()
    dst = Path(args.dst_root).expanduser()
    if dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{dst} exists — pass --overwrite to replace it")
        shutil.rmtree(dst)

    import pandas as pd

    from lerobot.robots.so_follower.dynamics.dynamics_matrices import (
        SOArmDynamicsModel,
        get_default_urdf_path,
    )
    from lerobot.robots.so_follower.dynamics.ekf_state_estimator import EKFConfig, EKFEstimator
    from lerobot.robots.so_follower.dynamics.tcp_wrench_processor import TCPWrenchProcessorStep

    # ── Copy dataset skeleton (videos + meta + data; parquet rewritten below) ──
    print(f"Copying {src} → {dst} …")
    shutil.copytree(src, dst)

    info = json.loads((dst / "meta" / "info.json").read_text())
    state_names: list[str] = info["features"]["observation.state"]["names"]
    hpi_names: list[str] = info["features"]["observation.hpi"]["names"]
    fps = float(info["fps"])
    sidx = {n: i for i, n in enumerate(state_names)}
    hidx = {n: i for i, n in enumerate(hpi_names)}

    # column indices
    raw_idx = {m: {k: sidx[f"{m}.{k}"] for k in ("pos", "vel_hw", "current_raw", "load_raw")} for m in MOTORS}
    derived_idx = {m: {s: sidx[f"{m}.{s}"] for s in DERIVED_SUFFIXES} for m in MOTORS}
    wrench_sidx = [sidx[k] for k in WRENCH_KEYS]
    hpi_grip_sidx = [sidx[k] for k in ("hpi/gripper/tau_ext", "hpi/gripper/q", "hpi/gripper/dq")]

    # ── Estimator (DOB EKF, tuned defaults) + stateless TCP wrench step ───────
    model = SOArmDynamicsModel(get_default_urdf_path(args.robot_type),
                               robot_type=args.robot_type, use_symbolic=True)
    est = EKFEstimator(model, MOTORS, robot_type=args.robot_type,
                       robot_id=args.robot_id, ekf_config=EKFConfig())
    tcp_step = TCPWrenchProcessorStep(motor_names=MOTORS, robot_type=args.robot_type)
    assert tcp_step._initialized, "TCP wrench step failed to initialize"

    # ── Rewrite every data parquet ─────────────────────────────────────────────
    data_files = sorted((dst / "data").rglob("*.parquet"))
    ep_stats_state: dict[int, dict] = {}
    ep_stats_hpi: dict[int, dict] = {}
    all_state, all_hpi = [], []

    for pf in data_files:
        df = pd.read_parquet(pf)
        state = np.stack(df["observation.state"].to_numpy())   # (N, 117) float32
        hpi = np.stack(df["observation.hpi"].to_numpy())       # (N, 9)
        episodes = df["episode_index"].to_numpy()
        timestamps = df["timestamp"].to_numpy()

        for ep in np.unique(episodes):
            rows = np.where(episodes == ep)[0]
            est.reset()
            for k, r in enumerate(rows):
                sv = state[r]
                q_deg = np.array([sv[raw_idx[m]["pos"]] for m in MOTORS], float)
                q = np.deg2rad(q_deg)
                dq_hw = np.deg2rad(np.array([sv[raw_idx[m]["vel_hw"]] for m in MOTORS], float))
                i_raw = np.array([sv[raw_idx[m]["current_raw"]] for m in MOTORS], float)
                load_raw = np.array([sv[raw_idx[m]["load_raw"]] for m in MOTORS], float)
                t = float(timestamps[r]) if np.isfinite(timestamps[r]) else k / fps

                res = est.step(q=q, dq_hw=dq_hw, i_motor_raw=i_raw, load_raw=load_raw, t=t)

                for j, m in enumerate(MOTORS):
                    di = derived_idx[m]
                    sv[di["filtered/vel_rad"]] = res.vel_rad[j]
                    sv[di["filtered/current"]] = res.current_filtered[j]
                    sv[di["estimated/tau_ext"]] = res.tau_ext[j]
                    sv[di["model/tau_motor"]] = res.tau_motor[j]
                    sv[di["model/tau_gravity"]] = res.tau_gravity[j]
                    sv[di["model/tau_friction"]] = res.tau_friction[j]
                    sv[di["model/tau_coriolis"]] = res.tau_coriolis[j]
                    sv[di["model/tau_inertial"]] = res.tau_inertial[j]
                    sv[di["model/tau_model"]] = res.tau_model[j]

                # TCP wrench + gripper HPI via the production (stateless) step
                obs = {f"{m}.pos": float(q_deg[j]) for j, m in enumerate(MOTORS)}
                obs.update({f"{m}.estimated/tau_ext": float(res.tau_ext[j]) for j, m in enumerate(MOTORS)})
                obs.update({f"{m}.vel_hw": float(np.rad2deg(dq_hw[j])) for j, m in enumerate(MOTORS)})
                obs = tcp_step.observation(obs)

                for si, key in zip(wrench_sidx, WRENCH_KEYS):
                    sv[si] = obs[key]
                for si, key in zip(hpi_grip_sidx,
                                   ("hpi/gripper/tau_ext", "hpi/gripper/q", "hpi/gripper/dq")):
                    sv[si] = obs[key]
                hv = hpi[r]
                for key in HPI_KEYS:
                    hv[hidx[key]] = obs[key]

            ep_state = state[rows]
            ep_hpi = hpi[rows]
            ep_stats_state[int(ep)] = _stats_for(ep_state)
            ep_stats_hpi[int(ep)] = _stats_for(ep_hpi)
            print(f"  episode {int(ep):3d}: {len(rows)} frames recomputed", flush=True)

        all_state.append(state)
        all_hpi.append(hpi)
        df["observation.state"] = list(state)
        df["observation.hpi"] = list(hpi)
        df.to_parquet(pf, index=False)
        print(f"✅ rewrote {pf.relative_to(dst)} ({len(df)} rows)", flush=True)

    # ── Recompute per-episode stats in episodes parquet ────────────────────────
    for epf in sorted((dst / "meta" / "episodes").rglob("*.parquet")):
        edf = pd.read_parquet(epf)
        for feat, stats_by_ep in (("observation.state", ep_stats_state),
                                  ("observation.hpi", ep_stats_hpi)):
            for stat in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"):
                col = f"stats/{feat}/{stat}"
                if col in edf.columns:
                    edf[col] = [
                        np.asarray(stats_by_ep[int(e)][stat], dtype=np.float32)
                        if int(e) in stats_by_ep else edf[col].iloc[i]
                        for i, e in enumerate(edf["episode_index"])
                    ]
        edf.to_parquet(epf, index=False)
        print(f"✅ updated per-episode stats in {epf.relative_to(dst)}", flush=True)

    # ── Recompute global stats.json for the modified features ─────────────────
    stats = json.loads((dst / "meta" / "stats.json").read_text())
    for feat, chunks in (("observation.state", all_state), ("observation.hpi", all_hpi)):
        g = _stats_for(np.concatenate(chunks, axis=0))
        stats[feat] = {k: (v.tolist() if k != "count" else [int(v[0])]) for k, v in g.items()}
    (dst / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))
    print("✅ updated meta/stats.json", flush=True)

    print(f"\n✅ DONE — new EKF dataset at {dst}", flush=True)


if __name__ == "__main__":
    main()
