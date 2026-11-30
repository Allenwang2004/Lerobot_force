#!/usr/bin/env python
"""Count pick-and-hold events from the stored world-frame TCP force (tcp/wrench/fz).

Sanity check that the estimated force actually responds to a payload: record a
teleop episode where you repeatedly pick an item, lift it, and HOLD STILL for a
few seconds, then put it down, release, lift the empty gripper back to roughly
the same pose and HOLD STILL again. This script

  1. finds the stretches where the arm is static (all arm joints slower than
     ``--static_vel_deg_s`` for at least ``--min_hold_s``),
  2. takes the median ``tcp/wrench/fz`` of each static stretch,
  3. splits the stretches into "empty" and "loaded" with a threshold
     (``--threshold_n``, or automatically halfway between the two clusters),
  4. counts empty -> loaded transitions as picks,

and, as an independent cross-check, counts gripper close events from
``gripper.pos``. It prints a table of the static stretches with the estimated
payload ((fz_loaded - fz_empty) / g), and saves a plot + CSV.

Record with the static-friction gate OFF, otherwise payloads below ~100-200 g
are absorbed as static friction while the arm is still:

    lerobot-record ... --enable_torque_estimator=true --estimation_method=ekf \\
        --use_static_gate=false

Usage:
    python scripts/hpi_count_picks.py \\
        --dataset_repo_id local/pick_test --dataset_root ~/datasets/hpi_experiment/pick_test \\
        --episode 0 --true_picks 5 --true_mass_g 100
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

FZ_KEY = "tcp/wrench/fz"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
G = 9.81


def load_episode(repo_id: str, root: str, episode: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (t (T,), fz (T,), arm_q_deg (T, 5), gripper_pos (T,)) for one episode."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    names = list(ds.meta.names["observation.state"])
    missing = [k for k in [FZ_KEY] + [f"{j}.pos" for j in ARM_JOINTS + ["gripper"]] if k not in names]
    if missing:
        raise SystemExit(
            f"{missing} not in observation.state of {repo_id}. Record with "
            "--enable_torque_estimator=true so the TCP wrench is stored."
        )
    hf = ds.hf_dataset.with_format("numpy")
    state = np.asarray(hf["observation.state"], dtype=float)
    ep_idx = np.asarray(hf["episode_index"]).astype(int)
    ts = np.asarray(hf["timestamp"], dtype=float)
    mask = ep_idx == episode
    if not mask.any():
        raise SystemExit(f"Episode {episode} not found (have {sorted(set(ep_idx.tolist()))})")
    order = np.argsort(ts[mask])
    s = state[mask][order]
    t = ts[mask][order]
    fz = s[:, names.index(FZ_KEY)]
    q = np.stack([s[:, names.index(f"{j}.pos")] for j in ARM_JOINTS], axis=1)
    grip = s[:, names.index("gripper.pos")]
    return t, fz, q, grip


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x.copy()
    k = np.ones(n) / n
    pad = n // 2
    return np.convolve(np.pad(x, (pad, n - 1 - pad), mode="edge"), k, mode="valid")


def static_segments(t: np.ndarray, q: np.ndarray, vel_thr: float, min_hold_s: float, smooth_n: int) -> list[tuple[int, int]]:
    """[start, end) index ranges where every arm joint moves slower than vel_thr deg/s."""
    qs = np.stack([moving_average(q[:, i], smooth_n) for i in range(q.shape[1])], axis=1)
    dt = np.gradient(t)
    dt[dt <= 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 1 / 30
    speed = np.max(np.abs(np.gradient(qs, axis=0) / dt[:, None]), axis=1)
    still = speed < vel_thr
    segs, start = [], None
    for i, s in enumerate(np.append(still, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if t[i - 1] - t[start] >= min_hold_s:
                segs.append((start, i))
            start = None
    return segs


def two_level_threshold(values: np.ndarray) -> float:
    """1-D 2-means split; returns the midpoint between the two cluster centres."""
    v = np.sort(values)
    if len(v) < 2:
        return float(v[0]) if len(v) else 0.0
    best, best_cost = None, np.inf
    for i in range(1, len(v)):
        a, b = v[:i], v[i:]
        cost = a.var() * len(a) + b.var() * len(b)
        if cost < best_cost:
            best_cost, best = cost, 0.5 * (a.mean() + b.mean())
    return float(best)


def count_gripper_closes(grip: np.ndarray) -> tuple[int, float, float]:
    """Count open->closed transitions with hysteresis between the 10th/90th percentiles."""
    lo, hi = np.percentile(grip, 10), np.percentile(grip, 90)
    if hi - lo < 5.0:  # gripper barely moved
        return 0, lo, hi
    close_thr, open_thr = lo + 0.3 * (hi - lo), lo + 0.7 * (hi - lo)
    state_open = grip[0] > close_thr
    n = 0
    for g in grip:
        if state_open and g < close_thr:
            state_open, n = False, n + 1
        elif not state_open and g > open_thr:
            state_open = True
    return n, close_thr, open_thr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--static_vel_deg_s", type=float, default=3.0, help="arm counts as still below this joint speed")
    p.add_argument("--min_hold_s", type=float, default=1.5, help="shortest still stretch to use")
    p.add_argument("--trim_s", type=float, default=0.3, help="drop this much at both ends of each still stretch")
    p.add_argument("--threshold_n", type=float, default=None, help="empty/loaded fz split (N); auto if omitted")
    p.add_argument("--true_picks", type=int, default=None, help="how many times you actually picked (for the report)")
    p.add_argument("--true_mass_g", type=float, default=None, help="real item mass (for the report)")
    p.add_argument("--output_dir", default="outputs/count_picks")
    args = p.parse_args()

    t, fz, q, grip = load_episode(args.dataset_repo_id, str(Path(args.dataset_root).expanduser()), args.episode)
    t = t - t[0]
    fps = 1.0 / np.median(np.diff(t)) if len(t) > 1 else 30.0
    segs = static_segments(t, q, args.static_vel_deg_s, args.min_hold_s, smooth_n=max(1, int(round(0.2 * fps))))
    trim = int(round(args.trim_s * fps))
    segs = [(a + trim, b - trim) for a, b in segs if b - a > 2 * trim + 2]
    if not segs:
        raise SystemExit("No still stretches found — hold the arm still for >= --min_hold_s after each pick/place.")

    seg_fz = np.array([np.median(fz[a:b]) for a, b in segs])
    seg_sd = np.array([np.std(fz[a:b]) for a, b in segs])
    thr = args.threshold_n if args.threshold_n is not None else two_level_threshold(seg_fz)
    loaded = seg_fz > thr

    picks, events = 0, []
    for i in range(1, len(segs)):
        if loaded[i] and not loaded[i - 1]:
            picks += 1
            events.append(i)
    if loaded[0]:  # started already holding the item
        picks += 1
        events.insert(0, 0)

    empty_lvl = np.median(seg_fz[~loaded]) if (~loaded).any() else np.nan
    loaded_lvl = np.median(seg_fz[loaded]) if loaded.any() else np.nan
    noise = np.median(seg_sd)
    gap = loaded_lvl - empty_lvl
    n_close, close_thr, open_thr = count_gripper_closes(grip)

    print(f"\nEpisode {args.episode}: {t[-1]:.1f} s, {len(t)} frames @ {fps:.0f} Hz, {len(segs)} still stretches")
    print(f"{'#':>3} {'t_start':>8} {'t_end':>7} {'fz_med(N)':>10} {'fz_sd':>6}  state")
    for i, ((a, b), v, sd, ld) in enumerate(zip(segs, seg_fz, seg_sd, loaded)):
        mark = "  <- pick" if i in events else ""
        print(f"{i:>3} {t[a]:8.1f} {t[b - 1]:7.1f} {v:10.3f} {sd:6.3f}  {'LOADED' if ld else 'empty '}{mark}")
    print(f"\nThreshold: {thr:.3f} N ({'given' if args.threshold_n is not None else 'auto 2-means'})")
    print(f"Empty level {empty_lvl:.3f} N, loaded level {loaded_lvl:.3f} N, gap {gap:.3f} N")
    print(f"  -> estimated payload ~{gap / G * 1000:.0f} g" + (f" (true {args.true_mass_g:.0f} g)" if args.true_mass_g else ""))
    print(f"Typical in-stretch noise (sd) {noise:.3f} N -> gap/noise = {gap / noise if noise > 0 else np.inf:.1f}")
    print(f"\nPicks from force:          {picks}")
    print(f"Gripper close events:      {n_close}   (cross-check from gripper.pos)")
    if args.true_picks is not None:
        print(f"Your count:                {args.true_picks}")
    if not np.isfinite(gap) or noise <= 0 or gap / noise < 3:
        print("\nWARNING: empty and loaded levels are not clearly separated (gap/noise < 3).")
        print("  The force may not be resolving this payload. Check --use_static_gate=false was used,")
        print("  hold the same pose for empty and loaded, or try a heavier item.")

    out = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "still_stretches.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "t_start_s", "t_end_s", "fz_median_n", "fz_sd_n", "loaded", "pick_event"])
        for i, ((a, b), v, sd, ld) in enumerate(zip(segs, seg_fz, seg_sd, loaded)):
            w.writerow([i, round(t[a], 3), round(t[b - 1], 3), round(v, 4), round(sd, 4), int(ld), int(i in events)])

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 6), height_ratios=[2, 1])
        ax1.plot(t, fz, color="0.6", lw=0.8, label="tcp/wrench/fz (world, up)")
        for i, ((a, b), v, ld) in enumerate(zip(segs, seg_fz, loaded)):
            ax1.hlines(v, t[a], t[b - 1], colors="tab:red" if ld else "tab:blue", lw=3)
            if i in events:
                ax1.axvline(t[a], color="tab:red", ls=":", lw=1)
        ax1.axhline(thr, color="k", ls="--", lw=1, label=f"threshold {thr:.2f} N")
        ax1.set_ylabel("fz (N)")
        ax1.set_title(f"Picks from force: {picks}   gripper closes: {n_close}"
                      + (f"   your count: {args.true_picks}" if args.true_picks is not None else "")
                      + f"   payload ~{gap / G * 1000:.0f} g")
        ax1.legend(loc="upper right")
        ax2.plot(t, grip, color="tab:green", lw=1)
        ax2.axhline(close_thr, color="tab:green", ls=":", lw=1)
        ax2.set_ylabel("gripper.pos")
        ax2.set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(out / "picks.png", dpi=120)
        print(f"\nSaved {out / 'picks.png'} and {out / 'still_stretches.csv'}")
    except ImportError:
        print(f"\nmatplotlib not installed — saved only {out / 'still_stretches.csv'}")


if __name__ == "__main__":
    main()
