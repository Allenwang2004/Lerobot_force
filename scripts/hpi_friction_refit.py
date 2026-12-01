#!/usr/bin/env python
"""Re-fit SO-arm joint friction from a FREE-SPACE recording (no contact).

In free space the external torque is zero, so the rigid-body balance gives the friction
that the model must supply, per frame and joint:

    τ_friction = τ_motor − G(q) − C(q,dq)·dq − M(q)·ddq

This script replays a free-space dataset through the (validated) LPF recompute path to get
each term with consistent filtering, forms that residual vs. the filtered joint velocity,
and re-fits the friction model per joint with a physical-prior regularizer — fixing overfit
calibrations (e.g. the E021 sweep's viscous_B=1.78 on shoulder_lift). Writes a new
calibration JSON; pass --apply to also install it at the live calibration path.

IMPORTANT: record with NO contact / nothing grasped — just move the arm around through a
rich range of speeds for ~1 min so each joint sees varied velocity.

    PYTHONPATH=$(pwd)/src conda run -n lerobot python scripts/hpi_friction_refit.py \
        --dataset_repo_id <user/free_space> --dataset_root <path> --robot_id my_arm_002
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> None:
    p = argparse.ArgumentParser(description="Re-fit friction from a free-space recording")
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--robot_id", default="my_arm_002")
    p.add_argument("--robot_type", default="so101_follower")
    p.add_argument("--episodes", nargs="*", type=int, default=None,
                   help="episode indices to use (default: all). Use only 0-load episodes.")
    p.add_argument("--min_vel_rad_s", type=float, default=0.05,
                   help="drop |dq| below this (reversal/zero-cross noise)")
    p.add_argument("--regularization_weight", type=float, default=0.5,
                   help="pull params toward physical priors (higher = stronger)")
    p.add_argument("--output", default=None, help="output JSON (default outputs/friction_refit/<id>_dynamics_refit.json)")
    p.add_argument("--apply", action="store_true", help="also install at the live calibration path")
    args = p.parse_args()

    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import build_recompute_context, iter_episode_frames
    from lerobot.robots.so_follower.dynamics.calibration import _FRICTION_PRIOR, _fit_model_a, _fit_model_b
    from lerobot.robots.so_follower.dynamics.friction_calibration import (
        DEFAULT_FRICTION_MODEL,
        MODEL_A_NAME,
        MODEL_B_NAME,
        normalize_friction_model_name,
        resolve_friction_parameters,
        save_dynamics_calibration_payload,
    )

    ds = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    names = list(ds.meta.names["observation.state"])
    eps = args.episodes if args.episodes is not None else list(range(ds.num_episodes))
    print(f"Loaded {args.dataset_repo_id}: {ds.num_episodes} eps; using {eps}")

    ctx = build_recompute_context(robot_id=args.robot_id, robot_type=args.robot_type, sample_hz=float(ds.fps))

    # Collect per-joint (dq, N, friction_target).
    acc = {m: {"dq": [], "N": [], "tgt": []} for m in MOTORS}
    for ep in eps:
        ctx.reset()
        for rel_i, (_a, frame) in enumerate(iter_episode_frames(ds, ep)):
            t = float(frame.get("timestamp", rel_i / ds.fps))
            out = ctx.step(frame, names, t=t)
            dq = np.asarray(out["vel_rad"])
            tmot = np.asarray(out["tau_motor"]); g = np.asarray(out["tau_gravity"])
            c = np.asarray(out["tau_coriolis"]); iner = np.asarray(out["tau_inertial"])
            tgt = tmot - g - c - iner          # = friction in free space
            N = g + c + iner                   # load proxy for load-dependent term
            for j, m in enumerate(MOTORS):
                acc[m]["dq"].append(dq[j]); acc[m]["N"].append(N[j]); acc[m]["tgt"].append(tgt[j])

    per_motor = {}
    print(f"\n{'joint':<14}{'B_old':>7}{'B_new':>7}{'Fc_new':>8}{'Fs_new':>8}{'R2':>7}{'n':>7}")
    for m in MOTORS:
        dq = np.asarray(acc[m]["dq"]); N = np.asarray(acc[m]["N"]); tgt = np.asarray(acc[m]["tgt"])
        mask = np.abs(dq) >= args.min_vel_rad_s
        dq, N, tgt = dq[mask], N[mask], tgt[mask]
        old = resolve_friction_parameters(m, robot_type=args.robot_type, robot_id=args.robot_id)
        if len(dq) < 50:
            print(f"{m:<14}  too few samples ({len(dq)}) — keeping old calibration")
            per_motor[m] = {"selected_model": DEFAULT_FRICTION_MODEL,
                            "models": {DEFAULT_FRICTION_MODEL: {k: old[k] for k in
                                       ("viscous_B", "coulomb_Fc", "stribeck_Fs", "stribeck_vs", "epsilon", "delta", "kappa")}}}
            continue
        w = np.ones_like(dq)
        fa = _fit_model_a(dq, N, tgt, w, prior=_FRICTION_PRIOR, regularization_weight=args.regularization_weight)
        fb = _fit_model_b(dq, N, tgt, w, prior=_FRICTION_PRIOR, regularization_weight=args.regularization_weight)
        best = fb if fb.r2 >= fa.r2 else fa
        per_motor[m] = {
            "selected_model": best.model_name,
            "weight": 1.0,
            "models": {
                fa.model_name: {**fa.parameters, "rmse": fa.rmse, "mae": fa.mae, "r2": fa.r2},
                fb.model_name: {**fb.parameters, "rmse": fb.rmse, "mae": fb.mae, "r2": fb.r2},
            },
        }
        bp = best.parameters
        print(f"{m:<14}{old['viscous_B']:>7.2f}{bp['viscous_B']:>7.2f}{bp['coulomb_Fc']:>8.3f}"
              f"{bp.get('stribeck_Fs', 0):>8.3f}{best.r2:>7.3f}{len(dq):>7d}")

    payload = {
        "robot_id": args.robot_id,
        "robot_type": args.robot_type,
        "selected_model": DEFAULT_FRICTION_MODEL,
        "default_model": DEFAULT_FRICTION_MODEL,
        "calibration_method": "free_space_refit",
        "source_dataset_repo_id": args.dataset_repo_id,
        "per_motor": per_motor,
        "friction_parameters": per_motor,
        "models": [MODEL_A_NAME, MODEL_B_NAME],
    }
    out = Path(args.output) if args.output else Path("outputs/friction_refit") / f"{args.robot_id}_dynamics_refit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\n✅ wrote {out}")
    if args.apply:
        path = save_dynamics_calibration_payload(payload, robot_id=args.robot_id)
        print(f"✅ installed live calibration at {path}")
    else:
        print("Review it, then re-run with --apply (or copy to the calibration dir) to use it live.")


if __name__ == "__main__":
    main()
