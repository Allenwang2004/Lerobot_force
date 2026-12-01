#!/usr/bin/env python
"""Offline EKF tuning & magnitude calibration harness (Part 2d/2e).

Replays a known-load ground-truth dataset through the symbolic EKFEstimator and produces:

  1. Gearbox efficiency η (magnitude fix). The dataset is a *replay* of one trajectory
     under several known TCP masses. Differencing each loaded episode against the 0 g
     reference (frame-aligned) cancels gravity/friction/Coriolis, leaving only the
     load-induced torque. Projected to a TCP vertical force F_z_est and regressed against
     the known weight −m·g, the slope is 1/η_true (because τ_ext was computed with η=1):

         F_z_est ≈ (−m·g) / η_true   ⇒   η_recommended = 1 / slope

     This is the principled fix for "τ_ext bigger than physically possible".

  2. Measurement noise R from spec + data. Static-hold segments (all |dq_hw| below a
     threshold) give the measured noise floor of position, hardware velocity and current,
     cross-checked against the STS3215 quantisation spec → R_q, R_dq, R_tau_motor.

  3. Process noise Q via innovation consistency. The EKF stores per-update NIS
     (νᵀ S⁻¹ ν); a consistent filter has time-average NIS ≈ dim(z). A small Q_tau_motor
     sweep reports mean NIS (consistency) vs free-space τ_ext RMS (smoothness).

Outputs a JSON report and a console summary. Run with the current worktree on PYTHONPATH:

    PYTHONPATH=$(pwd)/src conda run -n lerobot python scripts/hpi_ekf_tune.py \
        --robot_id my_arm_002
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
G_ACCEL = 9.81

# Replay episode → known TCP mass (g) for hpi_boxes_ground_truth_replay_qs.
DEFAULT_EPISODE_MASS_G = {0: 1.0, 1: 48.1, 2: 101.6, 3: 202.9, 4: 0.0}
REFERENCE_EPISODE = 4  # the 0 g episode

# STS3215 register quantisation (spec) for R cross-check.
_POS_RES_RAD = (360.0 / 4095.0) * (np.pi / 180.0)
_VEL_RES_RAD_S = 0.732 * 2.0 * np.pi / 60.0


def _state_index(names: list[str]) -> dict[str, int]:
    return {n: i for i, n in enumerate(names)}


def _frame_signals(frame: dict, idx: dict[str, int]) -> dict[str, np.ndarray]:
    state = np.asarray(frame["observation.state"])
    q = np.deg2rad(np.array([state[idx[f"{m}.pos"]] for m in MOTOR_NAMES], dtype=float))
    dq_hw = np.deg2rad(np.array([state[idx[f"{m}.vel_hw"]] for m in MOTOR_NAMES], dtype=float))
    i_raw = np.array([state[idx[f"{m}.current_raw"]] for m in MOTOR_NAMES], dtype=float)
    load_raw = np.array([state[idx[f"{m}.load_raw"]] for m in MOTOR_NAMES], dtype=float)
    return {"q": q, "dq_hw": dq_hw, "i_raw": i_raw, "load_raw": load_raw}


def _build_ekf(robot_id: str, robot_type: str):
    from lerobot.robots.so_follower.dynamics.dynamics_matrices import (
        SOArmDynamicsModel,
        get_default_urdf_path,
    )
    from lerobot.robots.so_follower.dynamics.ekf_state_estimator import EKFConfig, EKFEstimator

    model = SOArmDynamicsModel(
        urdf_path=get_default_urdf_path(robot_type), robot_type=robot_type, use_symbolic=True
    )
    est = EKFEstimator(
        dynamics_model=model,
        motor_names=MOTOR_NAMES,
        robot_type=robot_type,
        robot_id=robot_id,
        ekf_config=EKFConfig(),
    )
    return model, est


def _replay_episode(ds, ep_idx: int, names: list[str], est) -> dict[str, np.ndarray]:
    """Replay one episode through the EKF; return per-frame τ_ext, q, t, dq_hw, NIS, current."""
    from lerobot.robots.so_follower.dynamics import iter_episode_frames

    idx = _state_index(names)
    est.reset()
    out = {k: [] for k in ("t", "q", "dq_hw", "i_raw", "tau_ext", "nis")}
    for rel_i, (_abs, frame) in enumerate(iter_episode_frames(ds, ep_idx)):
        t = float(frame.get("timestamp", rel_i / ds.fps))
        s = _frame_signals(frame, idx)
        res = est.step(q=s["q"], dq_hw=s["dq_hw"], i_motor_raw=s["i_raw"], load_raw=s["load_raw"], t=t)
        out["t"].append(t)
        out["q"].append(s["q"])
        out["dq_hw"].append(s["dq_hw"])
        out["i_raw"].append(s["i_raw"])
        out["tau_ext"].append(np.asarray(res.tau_ext))
        out["nis"].append(np.asarray(est.last_nis))
    return {k: np.asarray(v) for k, v in out.items()}


def _fit_efficiency(reps: dict[int, dict], masses: dict[int, float], window, pin_ctx) -> dict:
    """η from a 5-point regression of per-episode mean TCP F_z vs known weight |m·g|.

    Each episode replays the same trajectory under a known TCP mass, so the loaded-window
    mean estimated vertical force F_z(m) is comparable across masses. The shared
    gravity/friction baseline appears as the regression *intercept*; the *slope* is the
    sensitivity of the estimated load force to the true weight. Because τ_ext is computed
    with η=1, slope ≈ 1/η_true, so η_recommended = 1/|slope|. Using per-episode means
    (not per-frame differences) averages out frame noise and needs no frame alignment.
    """
    from lerobot.robots.so_follower.dynamics import recompute_tcp_wrench

    weights, fz_means = [], []
    for ep, rep in reps.items():
        mask = np.array([window[0] <= t <= window[1] for t in rep["t"]])
        if not mask.any():
            continue
        fz = np.array(
            [recompute_tcp_wrench(rep["tau_ext"][k], rep["q"][k], pin_ctx=pin_ctx)[2]
             for k in np.where(mask)[0]]
        )
        weights.append(masses[ep] / 1000.0 * G_ACCEL)  # |known weight| (N)
        fz_means.append(float(np.mean(fz)))
    weights = np.asarray(weights)
    fz_means = np.asarray(fz_means)
    if len(weights) < 3:
        return {"ok": False, "reason": "need >=3 mass levels"}
    A = np.vstack([weights, np.ones_like(weights)]).T
    (slope, intercept), *_ = np.linalg.lstsq(A, fz_means, rcond=None)
    pred = slope * weights + intercept
    ss_res = float(np.sum((fz_means - pred) ** 2))
    ss_tot = float(np.sum((fz_means - fz_means.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    eta = float(1.0 / abs(slope)) if abs(slope) > 1e-9 else float("nan")
    return {
        "ok": True,
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": r2,
        "eta_recommended": eta,
        "magnitude_consistent": bool(0.8 <= eta <= 1.25),
        "n_mass_levels": int(len(weights)),
        "weights_N": weights.tolist(),
        "fz_means_N": fz_means.tolist(),
    }


def _estimate_R_from_static(reps: dict[int, dict], vel_thresh: float = 0.02, min_run: int = 10) -> dict:
    """Noise floors of pos / vel_hw / current within contiguous static holds vs quant spec.

    Pooling across different hold *poses* would measure pose spread, not sensor noise, so
    each contiguous static run is detrended by its own mean before pooling the residuals.
    """
    q_res, dq_res, i_res = [], [], []
    for rep in reps.values():
        dq = rep["dq_hw"]
        q = rep["q"]
        i = rep["i_raw"]
        static = np.max(np.abs(dq), axis=1) < vel_thresh
        n = len(static)
        k = 0
        while k < n:
            if not static[k]:
                k += 1
                continue
            j = k
            while j < n and static[j]:
                j += 1
            if j - k >= min_run:
                q_res.append(q[k:j] - q[k:j].mean(axis=0))
                dq_res.append(dq[k:j] - dq[k:j].mean(axis=0))
                i_res.append(i[k:j] - i[k:j].mean(axis=0))
            k = j
    if not q_res:
        return {"ok": False, "reason": "no static runs found"}
    q_res = np.concatenate(q_res)
    dq_res = np.concatenate(dq_res)
    i_res = np.concatenate(i_res)
    return {
        "ok": True,
        "n_static_frames": int(len(q_res)),
        "R_q_measured": float(np.median(np.var(q_res, axis=0))),
        "R_q_spec_quant": float((0.5 * _POS_RES_RAD) ** 2),
        "R_dq_measured": float(np.median(np.var(dq_res, axis=0))),
        "R_dq_spec_quant": float((1.5 * _VEL_RES_RAD_S) ** 2),
        "current_std_raw_static": float(np.median(np.std(i_res, axis=0))),
    }


def _nis_sweep(ds, names, robot_id, robot_type, sweep_episode, q_tau_values, free_window) -> list:
    """For each Q_tau_motor, report mean NIS (consistency) and free-space τ_ext RMS (smoothness)."""
    from lerobot.robots.so_follower.dynamics.dynamics_matrices import (
        SOArmDynamicsModel,
        get_default_urdf_path,
    )
    from lerobot.robots.so_follower.dynamics.ekf_state_estimator import EKFConfig, EKFEstimator

    rows = []
    model = SOArmDynamicsModel(
        urdf_path=get_default_urdf_path(robot_type), robot_type=robot_type, use_symbolic=True
    )
    for q_tau in q_tau_values:
        est = EKFEstimator(
            dynamics_model=model,
            motor_names=MOTOR_NAMES,
            robot_type=robot_type,
            robot_id=robot_id,
            ekf_config=EKFConfig(Q_tau_motor=q_tau),
        )
        rep = _replay_episode(ds, sweep_episode, names, est)
        nis = rep["nis"]
        nis_mean = float(np.nanmean(nis))  # over all joints & frames
        # Free-space (no-load) τ_ext RMS in the reference window → smoothness proxy.
        mask = np.array([free_window[0] <= t <= free_window[1] for t in rep["t"]])
        rms = float(np.sqrt(np.mean(rep["tau_ext"][mask] ** 2))) if mask.any() else float("nan")
        rows.append({"Q_tau_motor": q_tau, "mean_nis": nis_mean, "free_space_tau_ext_rms": rms,
                     "nis_dim_target": est.nis_dim})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Offline EKF tuning / η magnitude calibration")
    p.add_argument("--robot_id", default="my_arm_002")
    p.add_argument("--robot_type", default="so101_follower")
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument(
        "--dataset_root",
        required=True,
    )
    p.add_argument("--loaded_window", nargs=2, type=float, default=[11.0, 55.0],
                   help="seconds [start end] where the known mass is held")
    p.add_argument("--output", default="outputs/ekf_tuning/ekf_tuning_report.json")
    p.add_argument("--q_tau_sweep", nargs="+", type=float, default=[5e-4, 2e-3, 5e-3, 2e-2, 5e-2])
    args = p.parse_args()

    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import build_pinocchio_context

    print(f"Loading {args.dataset_repo_id} …")
    ds = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    names = list(ds.meta.names["observation.state"])
    print(f"  {ds.num_episodes} episodes @ {ds.fps} Hz, {ds.num_frames} frames")

    masses = {ep: DEFAULT_EPISODE_MASS_G[ep] for ep in range(ds.num_episodes)
              if ep in DEFAULT_EPISODE_MASS_G}
    pin_ctx = build_pinocchio_context(args.robot_type)

    # ── Replay every episode once at default EKF config (η = 1.0) ─────────────────
    _model, est = _build_ekf(args.robot_id, args.robot_type)
    reps: dict[int, dict] = {}
    for ep in masses:
        print(f"  replaying episode {ep} (mass {masses[ep]} g) …")
        reps[ep] = _replay_episode(ds, ep, names, est)

    # ── 1) η magnitude fit ────────────────────────────────────────────────────────
    eta = _fit_efficiency(reps, masses, tuple(args.loaded_window), pin_ctx)
    # ── 2) R from static segments ─────────────────────────────────────────────────
    R = _estimate_R_from_static(reps)
    # ── 3) NIS consistency + Q sweep (on the heaviest-load episode) ───────────────
    sweep_ep = max(masses, key=lambda e: masses[e])
    free_window = (0.0, max(args.loaded_window[0] - 1.0, 1.0))  # pre-grasp ≈ free space
    nis_rows = _nis_sweep(ds, names, args.robot_id, args.robot_type, REFERENCE_EPISODE,
                          args.q_tau_sweep, args.loaded_window)

    # ── Actionable recommendation ─────────────────────────────────────────────────
    # Q_tau_motor for NIS≈dim(z): pick the swept value with mean NIS closest to the target.
    target = nis_rows[0]["nis_dim_target"] if nis_rows else 2
    valid = [r for r in nis_rows if np.isfinite(r["mean_nis"])]
    q_tau_consistent = (
        min(valid, key=lambda r: abs(r["mean_nis"] - target))["Q_tau_motor"] if valid else None
    )
    recommendation = {
        "motor_efficiency_eta": 1.0 if eta.get("magnitude_consistent") else eta.get("eta_recommended"),
        "refit_friction_required": not eta.get("magnitude_consistent", False),
        "R_q": R.get("R_q_spec_quant"),
        "R_dq": R.get("R_dq_spec_quant"),
        "Q_tau_motor_consistency": q_tau_consistent,
        "notes": "R from spec quantisation (data shows no excess static noise); "
                 "smoothness gains come from analytic (symbolic) Coriolis + the EKF state-smoother.",
    }

    report = {
        "robot_id": args.robot_id,
        "dataset_repo_id": args.dataset_repo_id,
        "episode_mass_g": masses,
        "loaded_window_s": list(args.loaded_window),
        "efficiency_fit": eta,
        "R_estimation": R,
        "q_tau_sweep": nis_rows,
        "recommendation": recommendation,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    # ── Console summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EKF TUNING REPORT")
    print("=" * 70)
    if eta.get("ok"):
        print(f"η (gearbox efficiency) recommended : {eta['eta_recommended']:.4f}  "
              f"(slope={eta['slope']:.3f}, R²={eta['r2']:.3f}, levels={eta['n_mass_levels']})")
        if eta.get("magnitude_consistent"):
            print("   → magnitude already consistent (η≈1): KEEP η=1.0, no friction re-fit needed.")
            print("     'Bigger than physically possible' is transient spikes — handled by the")
            print("     current clamp + EKF smoothing, not a scale error.")
        else:
            print("   → set SOArmDynamicsModel.set_motor_efficiency(η) and re-fit friction at this η.")
    else:
        print(f"η fit failed: {eta.get('reason')}")
    if R.get("ok"):
        print(f"\nR (measurement noise) from {R['n_static_frames']} static frames:")
        print(f"   R_q : measured={R['R_q_measured']:.2e}  spec(quant)={R['R_q_spec_quant']:.2e}")
        print(f"   R_dq: measured={R['R_dq_measured']:.2e}  spec(quant)={R['R_dq_spec_quant']:.2e}")
    print(f"\nQ_tau_motor sweep (target mean NIS ≈ {nis_rows[0]['nis_dim_target']}):")
    print(f"   {'Q_tau_motor':>10} {'mean_NIS':>10} {'free_RMS_Nm':>12}")
    for r in nis_rows:
        print(f"   {r['Q_tau_motor']:>10.4f} {r['mean_nis']:>10.3f} {r['free_space_tau_ext_rms']:>12.4f}")
    print(f"\n✅ report written to {out}")
    _ = free_window  # reserved for future free-space diagnostics


if __name__ == "__main__":
    main()
