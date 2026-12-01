#!/usr/bin/env python
"""One-time zero-load τ_ext tare: measure and store the empty-gripper residual.

With an EMPTY gripper the true external torque is zero — whatever the estimator
reports is the residual gravity/friction model error (the constant ~−11 g
weight-equivalent offset documented in docs/project/EXPERIMENT_JOURNAL_ARCH.md E030). This
script replays an empty-gripper recording through the estimator, averages the
per-joint τ_ext, and stores it as ``{robot_id}_tau_ext_tare.json`` next to the
friction calibration. ``TorqueEstimatorProcessorStep`` auto-loads and subtracts
it (``apply_tau_ext_tare=True``, the default), and the correction propagates to
the TCP wrench / HPI signals automatically.

IMPORTANT: re-run the tare whenever the friction calibration changes — the tare
is the residual *of a specific calibration*, not a robot constant.

Default data: the 0 g control episode of the known-load replay (episode 4 of
``hpi_boxes_ground_truth_replay_qs``, box-held window [11, 55] s) — matches the
task region the offset was measured in. A free-space recording covering the
workspace is a fine alternative (``--dataset_repo_id/--dataset_root/--episodes``).

    PYTHONPATH=$(pwd)/src conda run -n lerobot python scripts/hpi_tare_zero_load.py \
        --robot_id my_arm_002 --apply
"""

from __future__ import annotations

import argparse

import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot_id", default="my_arm_002")
    p.add_argument("--robot_type", default="so101_follower")
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root",
                   required=True)
    p.add_argument("--episodes", nargs="*", type=int, required=True,
                   help="EMPTY-GRIPPER episode indices (e.g. the 0 g control episode)")
    p.add_argument("--window", nargs=2, type=float, default=[11.0, 55.0],
                   help="time window (s) to average over; use 0 1e9 for full episodes")
    p.add_argument("--estimation_method", default="ekf", choices=["ekf", "lpf"])
    p.add_argument("--apply", action="store_true",
                   help="write the tare JSON to the live calibration dir (otherwise dry-run)")
    args = p.parse_args()

    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import iter_episode_frames
    from lerobot.robots.so_follower.dynamics.dynamics_matrices import (
        SOArmDynamicsModel,
        get_default_urdf_path,
    )
    from lerobot.robots.so_follower.dynamics.friction_calibration import (
        build_tau_ext_tare_path,
        save_tau_ext_tare,
    )

    ds = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    names = list(ds.meta.names["observation.state"])
    idx = {n: i for i, n in enumerate(names)}
    win_lo, win_hi = args.window

    if args.estimation_method == "ekf":
        from lerobot.robots.so_follower.dynamics.ekf_state_estimator import EKFConfig, EKFEstimator
        model = SOArmDynamicsModel(get_default_urdf_path(args.robot_type),
                                   robot_type=args.robot_type, use_symbolic=True)
        est = EKFEstimator(model, MOTORS, robot_type=args.robot_type,
                           robot_id=args.robot_id, ekf_config=EKFConfig())
    else:
        from lerobot.robots.so_follower.dynamics.lpf_state_estimator import LPFEstimator
        model = SOArmDynamicsModel(get_default_urdf_path(args.robot_type),
                                   robot_type=args.robot_type, use_symbolic=False)
        est = LPFEstimator(model, MOTORS, robot_type=args.robot_type,
                           robot_id=args.robot_id, sample_hz=float(ds.fps))

    samples: list[np.ndarray] = []
    qs: list[np.ndarray] = []
    for ep in args.episodes:
        est.reset()
        for ri, (_a, fr) in enumerate(iter_episode_frames(ds, ep)):
            t = ri / ds.fps
            st = np.asarray(fr["observation.state"])
            q = np.deg2rad([st[idx[f"{m}.pos"]] for m in MOTORS])
            dq = np.deg2rad([st[idx[f"{m}.vel_hw"]] for m in MOTORS])
            ir = np.array([st[idx[f"{m}.current_raw"]] for m in MOTORS], float)
            lr = np.array([st[idx[f"{m}.load_raw"]] for m in MOTORS], float)
            r = est.step(q=q, dq_hw=dq, i_motor_raw=ir, load_raw=lr, t=t)
            if win_lo <= t <= win_hi:
                samples.append(np.asarray(r.tau_ext, dtype=float))
                qs.append(q.copy())
        print(f"episode {ep}: {len(samples)} window samples accumulated")

    if len(samples) < 30:
        raise SystemExit(f"Only {len(samples)} samples in window — not enough for a tare")

    arr = np.asarray(samples)
    offsets = {m: float(arr[:, j].mean()) for j, m in enumerate(MOTORS)}
    stds = {m: float(arr[:, j].std()) for j, m in enumerate(MOTORS)}

    print(f"\nZero-load τ_ext tare ({args.estimation_method}, robot_id={args.robot_id}, "
          f"{len(samples)} frames):")
    print(f"  {'joint':<14}{'tare (N·m)':>12}{'std':>9}")
    for m in MOTORS:
        print(f"  {m:<14}{offsets[m]:>+12.4f}{stds[m]:>9.4f}")
    resid = arr - np.array([offsets[m] for m in MOTORS])
    print(f"  residual |mean| after tare: {np.abs(resid.mean(axis=0)).max():.2e} N·m (≈0 by construction)")

    # ── Wrench tare — measured on the JOINT-TARED signal ──────────────────────
    # mean(DLS(τ)) ≠ DLS(mean τ): the Jacobian projection is pose-dependent, so a
    # zero-mean joint signal still leaves a wrench-space residual. Stacked tares:
    # runtime applies τ̃ = τ − τ_tare (estimator step), then w̃ = DLS(τ̃) − w_tare
    # (TCP wrench step) — both zero-mean at empty gripper by construction.
    from lerobot.robots.so_follower.dynamics import recompute_tcp_wrench
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context

    pin_ctx = build_pinocchio_context(args.robot_type)
    tare_vec = np.array([offsets[m] for m in MOTORS])
    wrenches = np.asarray([
        recompute_tcp_wrench(arr[k] - tare_vec, qs[k], pin_ctx=pin_ctx)
        for k in range(len(arr))
    ])
    wrench_tare = wrenches.mean(axis=0)
    G_ACCEL = 9.81
    print(f"\nTCP wrench tare [fx fy fz tx ty tz]: {np.round(wrench_tare, 4).tolist()}")
    print(f"  (fz component ≙ {wrench_tare[2] / G_ACCEL * 1000:+.1f} g phantom weight removed)")

    if args.apply:
        path = save_tau_ext_tare(
            offsets, robot_id=args.robot_id,
            metadata={
                "estimation_method": args.estimation_method,
                "source_dataset_repo_id": args.dataset_repo_id,
                "source_episodes": args.episodes,
                "window_s": [win_lo, win_hi],
                "per_joint_std_Nm": stds,
                "tcp_wrench_tare": [float(v) for v in wrench_tare],
            },
        )
        print(f"\n✅ tare installed at {path}")
        print("   TorqueEstimatorProcessorStep will auto-load it (apply_tau_ext_tare=True).")
    else:
        print(f"\nDry-run — pass --apply to install at "
              f"{build_tau_ext_tare_path(args.robot_id)}")


if __name__ == "__main__":
    main()
