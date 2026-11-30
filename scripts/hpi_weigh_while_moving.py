#!/usr/bin/env python
"""Estimate a held item's weight from tcp/wrench/fz while the arm MOVES up and down.

Why moving: at standstill the SO-101's 345:1 gearbox friction holds most of the
gravity load (measured: motor supplies ~20 % of the shoulder's gravity torque),
so a small payload never shows up in the motor current. While a joint moves the
gear is not stuck, the motor has to carry the load, and the estimator's kinetic
friction model applies.

How friction is cancelled: friction opposes motion, so it biases fz one way on
the way UP and the other way on the way DOWN. Averaging the up and down means
cancels it:

    weight ≈ [ (fz_loaded_up − fz_empty_up) + (fz_loaded_down − fz_empty_down) ] / 2 / g

Loaded vs empty comes from the GRIPPER (independent of the force): the item is
"held" while gripper.pos sits inside ``--holding_gripper_range`` (the gripper
stops part-way because the item is between the fingers). Up/down comes from the
TCP height computed with forward kinematics.

Recording protocol (one episode, static gate off):
  - start empty: move the empty gripper slowly up and down 3-4 times (10-20 cm,
    ~1-2 s per stroke) in the area where you will hold the item
  - pick the item, then move it slowly up and down 3-4 times in the SAME area
  - put it down, release, and do the empty up/down strokes again
  - repeat the pick / strokes / release cycle N times

    lerobot-record ... --enable_torque_estimator=true --estimation_method=ekf --use_static_gate=false

Usage:
    python scripts/hpi_weigh_while_moving.py \\
        --dataset_repo_id local/weigh_test --dataset_root ~/datasets/hpi_experiment/weigh_test \\
        --holding_gripper_range 20 40 --true_picks 4 --true_mass_g 150
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

FZ_KEY = "tcp/wrench/fz"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
G = 9.81


def load_episode(repo_id: str, root: str, episode: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (t (T,), fz (T,), q_deg (T, 6), gripper_current_raw (T,)) for one episode, sorted by time."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    names = list(ds.meta.names["observation.state"])
    missing = [k for k in [FZ_KEY, "gripper.current_raw"] + [f"{j}.pos" for j in JOINTS] if k not in names]
    if missing:
        raise SystemExit(f"{missing} not in observation.state — record with --enable_torque_estimator=true")
    hf = ds.hf_dataset.with_format("numpy")
    state = np.asarray(hf["observation.state"], dtype=float)
    ep_idx = np.asarray(hf["episode_index"]).astype(int)
    ts = np.asarray(hf["timestamp"], dtype=float)
    mask = ep_idx == episode
    if not mask.any():
        raise SystemExit(f"Episode {episode} not found (have {sorted(set(ep_idx.tolist()))})")
    order = np.argsort(ts[mask])
    s = state[mask][order]
    q = np.stack([s[:, names.index(f"{j}.pos")] for j in JOINTS], axis=1)
    return ts[mask][order], s[:, names.index(FZ_KEY)], q, s[:, names.index("gripper.current_raw")]


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x.copy()
    pad = n // 2
    return np.convolve(np.pad(x, (pad, n - 1 - pad), mode="edge"), np.ones(n) / n, mode="valid")


def tcp_height(q_deg: np.ndarray, robot_type: str) -> np.ndarray:
    """TCP z (m) via forward kinematics, same URDF/frame/angle convention as TCPWrenchProcessorStep."""
    import pinocchio as pin

    from lerobot.robots.so_follower.dynamics.dynamics_matrices import get_default_urdf_path

    model = pin.buildModelFromUrdf(str(get_default_urdf_path(robot_type)))
    data = model.createData()
    fid = model.getFrameId("gripper_frame_link")
    z = np.empty(len(q_deg))
    for i, q in enumerate(np.deg2rad(q_deg)):
        pin.forwardKinematics(model, data, q)
        z[i] = pin.updateFramePlacement(model, data, fid).translation[2]
    return z


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where mask is True."""
    out, start = [], None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    return out


def mean_se(x: np.ndarray) -> tuple[float, float, int]:
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan, n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--robot_type", default="so101_follower")
    p.add_argument("--holding_gripper_range", type=float, nargs=2, required=True, metavar=("LO", "HI"),
                   help="gripper.pos range meaning 'closed on the item' (look at the gripper plot; "
                        "fully closed/empty and open must be outside it)")
    p.add_argument("--holding_min_gripper_current", type=float, default=10.0,
                   help="gripper.current_raw must also exceed this while holding (squeezing the item); "
                        "a half-open idle gripper reads ~0-5, a gripper closed on an item ~20-30")
    p.add_argument("--min_hold_s", type=float, default=2.0, help="shortest holding interval counted as a pick")
    p.add_argument("--vz_min", type=float, default=0.02, help="min |TCP vertical speed| (m/s) to count as moving")
    p.add_argument("--max_joint_vel_deg_s", type=float, default=90.0, help="drop faster frames (inertia)")
    p.add_argument("--gripper_still_deg_s", type=float, default=10.0, help="drop frames while the gripper moves")
    p.add_argument("--edge_s", type=float, default=0.25, help="drop this much after each direction change / grasp")
    p.add_argument("--min_frames", type=int, default=15, help="min frames per direction to trust a mean")
    p.add_argument("--min_detect_g", type=float, default=30.0, help="also require the estimate to exceed this")
    p.add_argument("--true_picks", type=int, default=None)
    p.add_argument("--true_mass_g", type=float, default=None)
    p.add_argument("--output_dir", default="outputs/weigh_while_moving")
    args = p.parse_args()

    t, fz, q, grip_cur = load_episode(args.dataset_repo_id, str(Path(args.dataset_root).expanduser()), args.episode)
    t = t - t[0]
    fps = 1.0 / np.median(np.diff(t))
    sm = max(1, int(round(0.2 * fps)))
    edge = int(round(args.edge_s * fps))

    # --- motion -------------------------------------------------------------
    qs = np.stack([moving_average(q[:, i], sm) for i in range(6)], axis=1)
    dt = np.gradient(t)
    qd = np.gradient(qs, axis=0) / dt[:, None]
    z = moving_average(tcp_height(qs, args.robot_type), sm)
    vz = np.gradient(z) / dt
    arm_fast = np.max(np.abs(qd[:, :5]), axis=1) > args.max_joint_vel_deg_s
    grip_moving = np.abs(qd[:, 5]) > args.gripper_still_deg_s
    direction = np.where(vz > args.vz_min, 1, np.where(vz < -args.vz_min, -1, 0))
    ok = (direction != 0) & ~arm_fast & ~grip_moving
    # drop the first `edge` frames of every up/down run (acceleration, gear lash)
    for a, b in intervals(direction == 1) + intervals(direction == -1):
        ok[a:min(a + edge, b)] = False

    # --- loaded vs empty from the gripper ------------------------------------
    lo, hi = args.holding_gripper_range
    in_range = (q[:, 5] >= lo) & (q[:, 5] <= hi)
    squeezing = moving_average(grip_cur, sm) > args.holding_min_gripper_current
    holding_raw = in_range & squeezing
    picks = [(a, b) for a, b in intervals(holding_raw) if t[b - 1] - t[a] >= args.min_hold_s]
    loaded = np.zeros(len(t), bool)
    for a, b in picks:
        loaded[min(a + edge, b):b] = True
    # empty = not squeezing anything (gripper idle at any opening); margin around grasp/release
    empty = ~squeezing
    for a, b in intervals(squeezing):
        empty[max(0, a - edge):min(len(t), b + edge)] = False

    e_up = mean_se(fz[ok & empty & (direction == 1)])
    e_dn = mean_se(fz[ok & empty & (direction == -1)])
    if min(e_up[2], e_dn[2]) < args.min_frames:
        raise SystemExit(
            f"Not enough EMPTY moving frames (up {e_up[2]}, down {e_dn[2]}). Do slow up/down strokes with the "
            "empty gripper, or check --holding_gripper_range (empty frames must be outside it)."
        )

    print(f"\nEpisode {args.episode}: {t[-1]:.1f} s @ {fps:.0f} Hz; usable moving frames {int(ok.sum())}")
    print(f"Empty reference: up {e_up[0]:+.3f} N (n={e_up[2]}), down {e_dn[0]:+.3f} N (n={e_dn[2]})"
          f"  -> friction split (up-down)/2 = {(e_up[0] - e_dn[0]) / 2:+.3f} N")
    print(f"\nHolding intervals (gripper.pos in [{lo:g}, {hi:g}] and gripper.current_raw > "
          f"{args.holding_min_gripper_current:g}): {len(picks)}")
    print(f"{'#':>3} {'t_start':>7} {'t_end':>6} {'n_up':>5} {'n_dn':>5} {'up Δfz':>8} {'dn Δfz':>8} {'mass (g)':>9} {'±2SE':>6}  force sees it?")

    rows, detected = [], 0
    for i, (a, b) in enumerate(picks):
        sel = np.zeros(len(t), bool)
        sel[a:b] = True
        l_up = mean_se(fz[ok & loaded & sel & (direction == 1)])
        l_dn = mean_se(fz[ok & loaded & sel & (direction == -1)])
        d_up, d_dn = l_up[0] - e_up[0], l_dn[0] - e_dn[0]
        if l_up[2] >= args.min_frames and l_dn[2] >= args.min_frames:
            mass = (d_up + d_dn) / 2 / G * 1000
            se = 0.5 * np.sqrt(l_up[1] ** 2 + e_up[1] ** 2 + l_dn[1] ** 2 + e_dn[1] ** 2) / G * 1000
            seen = mass > max(args.min_detect_g, 2 * se)
            verdict = "YES" if seen else "no"
        else:
            mass = se = np.nan
            seen = False
            verdict = "? (need both up and down strokes while holding)"
        detected += int(seen)
        print(f"{i:>3} {t[a]:7.1f} {t[b - 1]:6.1f} {l_up[2]:5d} {l_dn[2]:5d} {d_up:+8.3f} {d_dn:+8.3f} "
              f"{mass:9.0f} {2 * se:6.0f}  {verdict}")
        rows.append([i, round(t[a], 2), round(t[b - 1], 2), l_up[2], l_dn[2], round(d_up, 4), round(d_dn, 4),
                     round(mass, 1) if np.isfinite(mass) else "", round(2 * se, 1) if np.isfinite(se) else "", int(seen)])

    masses = np.array([r[7] for r in rows if r[7] != ""], dtype=float)
    print(f"\nPicks (gripper):        {len(picks)}")
    print(f"Picks the force saw:    {detected}")
    if args.true_picks is not None:
        print(f"Your count:             {args.true_picks}")
    if len(masses):
        print(f"Mass estimate:          median {np.median(masses):.0f} g over {len(masses)} picks"
              + (f"  (true {args.true_mass_g:.0f} g)" if args.true_mass_g else ""))

    out = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "picks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "t_start_s", "t_end_s", "n_up", "n_down", "dfz_up_n", "dfz_down_n", "mass_g", "pm_2se_g", "force_detected"])
        w.writerows(rows)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(13, 8), height_ratios=[2, 1, 1])
        ax1.plot(t, fz, color="0.75", lw=0.7, label="fz (all frames)")
        for cond, col, lab in [(ok & empty & (direction == 1), "tab:blue", "empty, up"),
                               (ok & empty & (direction == -1), "tab:cyan", "empty, down"),
                               (ok & loaded & (direction == 1), "tab:red", "holding, up"),
                               (ok & loaded & (direction == -1), "tab:orange", "holding, down")]:
            ax1.plot(t[cond], fz[cond], ".", ms=2.5, color=col, label=lab)
        for (a, b), r in zip(picks, rows):
            ax1.axvspan(t[a], t[b - 1], color="tab:red", alpha=0.07)
            if r[7] != "":
                ax1.text(0.5 * (t[a] + t[b - 1]), ax1.get_ylim()[1], f"{r[7]:.0f} g", ha="center", va="top", fontsize=9)
        ax1.set_ylabel("tcp/wrench/fz (N)")
        ax1.legend(loc="lower right", ncol=5, fontsize=8, markerscale=4)
        ax1.set_title(f"Picks (gripper): {len(picks)}   seen by force: {detected}"
                      + (f"   your count: {args.true_picks}" if args.true_picks is not None else "")
                      + (f"   median mass {np.median(masses):.0f} g" if len(masses) else ""))
        ax2.plot(t, z * 100, color="tab:purple", lw=1)
        ax2.set_ylabel("TCP height (cm)")
        ax3.plot(t, q[:, 5], color="tab:green", lw=1)
        ax3.axhspan(lo, hi, color="tab:green", alpha=0.12, label="holding range")
        ax3.set_ylabel("gripper.pos")
        ax3.set_xlabel("time (s)")
        ax3.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "weigh.png", dpi=120)
        print(f"\nSaved {out / 'weigh.png'} and {out / 'picks.csv'}")
    except ImportError:
        print(f"\nSaved {out / 'picks.csv'} (matplotlib not installed, no plot)")


if __name__ == "__main__":
    main()
