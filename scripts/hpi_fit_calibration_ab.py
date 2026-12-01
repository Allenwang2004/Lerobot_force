#!/usr/bin/env python
"""Two-step friction calibration: Cal A (free-space) + Cal B (load-dependent κ).

Cal A — fits the Stribeck "shape" parameters {viscous_B, coulomb_Fc, stribeck_Fs,
stribeck_vs, epsilon} per joint from a FREE-SPACE recording (no contact, varied
speeds): in free space τ_ext = 0, so τ_friction = τ_motor − G − C·dq − M·ddq.
κ is structurally unidentifiable here (N never varies) and is fixed at 0.

Cal B — fits κ (the load-coupling coefficient, friction per unit of carried load)
from the known-weight replay episodes, using Cal A as a ridge prior for the shape
parameters (complementary fine-tune, not a re-fit — see Vol I E023/E024). Joints
whose N range is below the identifiability gate keep κ = 0.

--apply installs the result as the LIVE calibration for --robot_id (the previous
file is backed up alongside with a .bak-<timestamp> suffix). After installing,
RE-RUN the zero-load tare (scripts/hpi_tare_zero_load.py --apply) — the tare is
the residual of a specific calibration.

    PYTHONPATH=$(pwd)/src conda run -n lerobot python scripts/hpi_fit_calibration_ab.py \
        --robot_id my_arm_002 --apply
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
PKEYS = ("viscous_B", "coulomb_Fc", "stribeck_Fs", "stribeck_vs", "epsilon", "delta", "kappa")


def _load_sibling(name: str):
    path = Path(__file__).parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot_id", default="my_arm_002")
    p.add_argument("--robot_type", default="so101_follower")
    p.add_argument("--freespace_repo_id", required=True)
    p.add_argument("--freespace_root", required=True)
    p.add_argument("--loaded_repo_id", required=True)
    p.add_argument("--loaded_root",
                   required=True)
    p.add_argument("--episode_mass_g", required=True,
                   help="episode:true_mass_g map for the loaded dataset")
    p.add_argument("--window", nargs=2, type=float, default=[11.0, 55.0])
    p.add_argument("--min_vel_rad_s", type=float, default=0.05)
    p.add_argument("--epsilon_min", type=float, default=0.05,
                   help="Floor for the tanh(dq/ε) smoothing width (rad/s). The fits only see "
                        "|dq| ≥ min_vel_rad_s samples, so ε below that is unconstrained "
                        "extrapolation — tiny fitted ε makes the κ·|N|·tanh(dq/ε) term flip "
                        "±κ·|N| on every near-zero velocity flicker (τ_ext chatter at "
                        "standstill, 4.8× jerk). Floored ε keeps the kinetic fit region "
                        "intact and smooths the standstill transition.")
    p.add_argument("--cal_a_regularization", type=float, default=0.5)
    p.add_argument("--cal_b_regularization", type=float, default=10.0)
    p.add_argument("--kappa_max", type=float, default=200.0)
    p.add_argument("--apply", action="store_true",
                   help="install as the live {robot_id}_dynamics.json (backs up the old one)")
    args = p.parse_args()

    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import build_recompute_context, iter_episode_frames
    from lerobot.robots.so_follower.dynamics.calibration import _FRICTION_PRIOR, _fit_model_a
    from lerobot.robots.so_follower.dynamics.friction_calibration import (
        build_dynamics_calibration_path,
        load_dynamics_calibration_payload,
        save_dynamics_calibration_payload,
    )
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context

    hldc = _load_sibling("hpi_load_dependent_calibration")
    ep_mass = {int(k): float(v) for k, v in
               (kv.split(":") for kv in args.episode_mass_g.split(","))}
    win_lo, win_hi = args.window

    # The recompute context (LPF 8/5/5) supplies consistently-filtered τ_motor/G/C/M·ddq
    # for BOTH fits. robot_id only affects its internal friction term, which neither fit
    # consumes (targets are formed from motor/gravity/coriolis/inertial terms only).
    ctx = build_recompute_context(robot_id=args.robot_id, robot_type=args.robot_type,
                                  sample_hz=30.0, velocity_filter_cutoff_hz=8.0,
                                  current_filter_cutoff_hz=5.0, acceleration_filter_cutoff_hz=5.0)
    pin_ctx = build_pinocchio_context(args.robot_type)

    # ── Cal A: free-space shape fit ────────────────────────────────────────────
    fs = LeRobotDataset(args.freespace_repo_id, root=args.freespace_root)
    fs_names = list(fs.meta.names["observation.state"])
    acc = {m: {"dq": [], "N": [], "tgt": []} for m in MOTORS}
    for ep in range(fs.num_episodes):
        ctx.reset()
        for ri, (_a, fr) in enumerate(iter_episode_frames(fs, ep)):
            out = ctx.step(fr, fs_names, t=ri / fs.fps)
            dq = np.asarray(out["vel_rad"])
            g = np.asarray(out["tau_gravity"]); c = np.asarray(out["tau_coriolis"])
            iner = np.asarray(out["tau_inertial"])
            tgt = np.asarray(out["tau_motor"]) - g - c - iner
            N = g + c + iner
            for j, m in enumerate(MOTORS):
                acc[m]["dq"].append(dq[j]); acc[m]["N"].append(N[j]); acc[m]["tgt"].append(tgt[j])

    cal_a: dict[str, dict[str, float]] = {}
    print(f"Cal A — free-space shape fit ({fs.num_episodes} episodes):")
    print(f"  {'joint':<14}{'B':>8}{'Fc':>8}{'Fs':>8}{'vs':>8}{'r2':>7}")
    for m in MOTORS:
        dq = np.asarray(acc[m]["dq"]); N = np.asarray(acc[m]["N"]); tgt = np.asarray(acc[m]["tgt"])
        mask = np.abs(dq) >= args.min_vel_rad_s
        fa = _fit_model_a(dq[mask], N[mask], tgt[mask], np.ones(int(mask.sum())),
                          prior=_FRICTION_PRIOR, regularization_weight=args.cal_a_regularization)
        prm = dict(fa.parameters); prm.setdefault("delta", 2.0); prm["kappa"] = 0.0
        prm["epsilon"] = max(float(prm.get("epsilon", 0.05)), args.epsilon_min)
        cal_a[m] = {k: float(prm.get(k, _FRICTION_PRIOR.get(k, 0.0))) for k in PKEYS}
        a = cal_a[m]
        print(f"  {m:<14}{a['viscous_B']:>8.3f}{a['coulomb_Fc']:>8.3f}"
              f"{a['stribeck_Fs']:>8.3f}{a['stribeck_vs']:>8.3f}{fa.r2:>7.3f}")

    # ── Cal B: κ fine-tune on the known-load episodes (Cal A as prior) ────────
    bx = LeRobotDataset(args.loaded_repo_id, root=args.loaded_root)
    bx_names = list(bx.meta.names["observation.state"])
    ld = {m: {"dq": [], "N": [], "tgt": []} for m in MOTORS}
    for ep, mass_g in ep_mass.items():
        ctx.reset()
        for fi, (_a, fr) in enumerate(iter_episode_frames(bx, ep)):
            t = fi / bx.fps
            out = ctx.step(fr, bx_names, t=t)
            if not (win_lo <= t <= win_hi):
                continue
            q = np.deg2rad([fr["observation.state"][bx_names.index(f"{m}.pos")] for m in MOTORS])
            tau_load = hldc._load_induced_joint_torque(pin_ctx, q, mass_g / 1000.0)
            tgt = (np.asarray(out["tau_motor"]) - np.asarray(out["tau_gravity"])
                   - np.asarray(out["tau_coriolis"]) - tau_load)
            dq = np.asarray(out["vel_rad"])
            for j, m in enumerate(MOTORS):
                ld[m]["dq"].append(dq[j]); ld[m]["N"].append(abs(tau_load[j])); ld[m]["tgt"].append(tgt[j])

    cal_b: dict[str, dict[str, float]] = {}
    fit_quality: dict[str, dict] = {}
    print(f"\nCal B — κ fine-tune on {len(ep_mass)} load levels (window {args.window}):")
    print(f"  {'joint':<14}{'kappa':>9}{'identif.':>9}{'rmse':>8}{'r2':>7}")
    for m in MOTORS:
        fit = hldc._fit_load_dependent_stribeck(
            np.asarray(ld[m]["dq"]), np.asarray(ld[m]["N"]), np.asarray(ld[m]["tgt"]),
            prior=cal_a[m], regularization_weight=args.cal_b_regularization,
            kappa_max=args.kappa_max,
        )
        cal_b[m] = {k: float(fit["parameters"].get(k, cal_a[m][k])) for k in PKEYS}
        cal_b[m]["epsilon"] = max(cal_b[m]["epsilon"], args.epsilon_min)
        fit_quality[m] = {k: fit[k] for k in ("rmse", "mae", "r2", "kappa_identifiable",
                                              "load_proxy_n_range_Nm")}
        print(f"  {m:<14}{cal_b[m]['kappa']:>9.4f}"
              f"{str(bool(fit['kappa_identifiable'])):>9}{fit['rmse']:>8.4f}{fit['r2']:>7.3f}")

    # ── Payload (live format: per_motor → {selected_model, models{...}}) ──────
    per_motor = {
        m: {
            "selected_model": "stribeck_load_dep",
            "weight": 1.0,
            "models": {"stribeck_load_dep": dict(cal_b[m])},
            "cal_a_prior": dict(cal_a[m]),
            "fit_quality": fit_quality[m],
        }
        for m in MOTORS
    }
    payload = {
        "robot_id": args.robot_id,
        "robot_type": args.robot_type,
        "selected_model": "stribeck_load_dep",
        "default_model": "stribeck_load_dep",
        "calibration_method": "cal_ab_freespace_plus_load_dep",
        "source_freespace_repo_id": args.freespace_repo_id,
        "source_loaded_repo_id": args.loaded_repo_id,
        "weight_levels_g": sorted(ep_mass.values()),
        "loaded_window_s": [win_lo, win_hi],
        "per_motor": per_motor,
        "friction_parameters": per_motor,
    }

    out = Path("outputs/calibration_ab") / f"{args.robot_id}_dynamics_cal_ab.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\n✅ wrote {out}")

    if args.apply:
        live = build_dynamics_calibration_path(args.robot_id)
        if live.is_file():
            bak = live.with_suffix(f".json.bak-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
            shutil.copy2(live, bak)
            print(f"   backed up previous live calibration → {bak}")
        path = save_dynamics_calibration_payload(payload, robot_id=args.robot_id)
        load_dynamics_calibration_payload.cache_clear()
        print(f"✅ installed live calibration at {path}")
        print("   NOW RE-RUN: scripts/hpi_tare_zero_load.py --robot_id "
              f"{args.robot_id} --apply  (tare is calibration-specific)")
    else:
        print("Dry-run — pass --apply to install as the live calibration (with backup).")


if __name__ == "__main__":
    main()
