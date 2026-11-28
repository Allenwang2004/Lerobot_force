#!/usr/bin/env python
"""Free-space noise of tcp/press_force, and false-trigger counts for candidate thresholds.

Reads the ``tcp/press_force`` column that the live pipeline (EKF/LPF estimator +
TCPWrenchProcessorStep with publish_local_wrench) stored in a recording made with
NO contact (e.g. the Phase 1.3 free-space dataset). Because it reads the stored
live values, the numbers match what Rerun showed during recording.

For each candidate on-threshold it replays ``ContactDetector`` over every episode
(start-up rezero over the first ``rezero_window_s``, as the live step does) and
counts how many times it would have falsely reported CONTACT. Use the table to
pick ``--contact_on_threshold_n`` for lerobot-record / lerobot-teleoperate: any
CONTACT event in free-space data is a false trigger.

Caveat: if the recording was made before the zero-load tare was installed, the
stored press force still contains that constant offset; the start-up rezero
removes a constant, but the pose-dependent part remains and is what this script
measures.

    PYTHONPATH=$(pwd)/src python scripts/hpi_press_force_noise.py \\
        --dataset_repo_id $HF_USER/freespace_$ROBOT_ID --dataset_root $DATA_ROOT/freespace_$ROBOT_ID
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger("press_force_noise")

PRESS_KEY = "tcp/press_force"


def load_press_force(repo_id: str, root: str, episodes: list[int] | None) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {episode_index: (timestamp_s (T,), press_force_n (T,))} from the stored column."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    names = list(ds.meta.names["observation.state"])
    if PRESS_KEY not in names:
        raise SystemExit(
            f"'{PRESS_KEY}' is not in observation.state of {repo_id}. Record with the N1 "
            "pipeline (TCPWrenchProcessorStep publish_local_wrench=True) first."
        )
    col = names.index(PRESS_KEY)
    hf = ds.hf_dataset.with_format("numpy")
    state = np.asarray(hf["observation.state"])
    ep_idx = np.asarray(hf["episode_index"]).astype(int)
    ts = np.asarray(hf["timestamp"], dtype=float)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ep in sorted(set(ep_idx.tolist())):
        if episodes is not None and ep not in episodes:
            continue
        mask = ep_idx == ep
        order = np.argsort(ts[mask])
        out[ep] = (ts[mask][order], state[mask, col][order].astype(float))
    if not out:
        raise SystemExit(f"No episodes selected (requested {episodes})")
    return out


def count_false_triggers(
    t: np.ndarray,
    force: np.ndarray,
    on_n: float,
    off_n: float,
    on_frames: int,
    off_frames: int,
    rezero_window_s: float,
) -> tuple[int, float]:
    """Replay ContactDetector with a start-up rezero.

    Returns:
        (number of FREE→CONTACT transitions, fraction of post-rezero frames in CONTACT).
    """
    from lerobot.robots.so_follower.dynamics.contact_detector import ContactDetector, ContactState

    det = ContactDetector(on_n, off_n, on_frames=on_frames, off_frames=off_frames, rezero_window_s=rezero_window_s)
    t0 = t[0]
    rezeroed = False
    events, contact_frames, counted = 0, 0, 0
    prev = ContactState.FREE
    for ti, fi in zip(t, force):
        state = det.update(fi, ti)
        if not rezeroed:
            if ti - t0 >= rezero_window_s:
                det.rezero()
                rezeroed = True
                prev = ContactState.FREE
            continue
        counted += 1
        contact_frames += int(state is ContactState.CONTACT)
        if prev is ContactState.FREE and state is ContactState.CONTACT:
            events += 1
        prev = state
    return events, contact_frames / max(counted, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--episodes", nargs="*", type=int, default=None, help="default: all episodes")
    p.add_argument("--candidate_on_n", nargs="+", type=float, default=[0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0],
                   help="on thresholds (N) to evaluate")
    p.add_argument("--off_ratio", type=float, default=0.5, help="off threshold = off_ratio × on threshold")
    p.add_argument("--on_frames", type=int, default=3)
    p.add_argument("--off_frames", type=int, default=5)
    p.add_argument("--rezero_window_s", type=float, default=0.3)
    p.add_argument("--output_dir", default=None,
                   help="default: outputs/press_force_noise/<timestamp> (never overwrites)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    out_dir = Path(args.output_dir or f"outputs/press_force_noise/{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=False)

    data = load_press_force(args.dataset_repo_id, args.dataset_root, args.episodes)

    # Noise statistics after removing each episode's start-up offset (what the live
    # detector sees after its rezero).
    residuals = []
    per_episode = {}
    for ep, (t, f) in data.items():
        start = t - t[0] < args.rezero_window_s
        offset = float(f[start].mean())
        r = f[~start] - offset
        residuals.append(r)
        per_episode[ep] = {
            "frames": int(len(f)),
            "raw_mean_n": float(f.mean()),
            "startup_offset_n": offset,
            "residual_std_n": float(r.std()),
            "residual_max_n": float(r.max()),
            "residual_min_n": float(r.min()),
        }
    res = np.concatenate(residuals)
    pct = {f"p{q}": float(np.percentile(res, q)) for q in (50, 95, 99, 99.9)}
    stats = {
        "frames": int(len(res)),
        "mean_n": float(res.mean()),
        "std_n": float(res.std()),
        "max_n": float(res.max()),
        "min_n": float(res.min()),
        **{k + "_n": v for k, v in pct.items()},
    }

    logger.info("Free-space press force after start-up rezero (%d frames, %d episodes):", len(res), len(data))
    logger.info("  mean %+.3f N  std %.3f N  min %+.3f N  max %+.3f N", stats["mean_n"], stats["std_n"],
                stats["min_n"], stats["max_n"])
    logger.info("  p95 %+.3f  p99 %+.3f  p99.9 %+.3f N", pct["p95"], pct["p99"], pct["p99.9"])
    for ep, s in per_episode.items():
        logger.info("  episode %d: offset %+.3f N, residual std %.3f N, max %+.3f N",
                    ep, s["startup_offset_n"], s["residual_std_n"], s["residual_max_n"])

    rows = []
    for on_n in args.candidate_on_n:
        off_n = args.off_ratio * on_n
        events = 0
        frac = []
        for t, f in data.values():
            e, fr = count_false_triggers(t, f, on_n, off_n, args.on_frames, args.off_frames, args.rezero_window_s)
            events += e
            frac.append(fr)
        rows.append({
            "on_threshold_n": on_n,
            "off_threshold_n": off_n,
            "on_in_std": on_n / stats["std_n"] if stats["std_n"] > 0 else float("inf"),
            "false_contact_events": events,
            "false_contact_frame_fraction": float(np.mean(frac)),
        })
    logger.info("\nFalse CONTACT events in free space (on_frames=%d, off_frames=%d):", args.on_frames, args.off_frames)
    logger.info("  %8s %8s %8s %8s %10s", "on (N)", "off (N)", "on/std", "events", "frames %")
    for r in rows:
        logger.info("  %8.2f %8.2f %8.1f %8d %10.2f", r["on_threshold_n"], r["off_threshold_n"], r["on_in_std"],
                    r["false_contact_events"], 100 * r["false_contact_frame_fraction"])

    with open(out_dir / "candidates.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "summary.json", "w") as fh:
        json.dump({"config": vars(args), "stats": stats, "per_episode": per_episode, "candidates": rows}, fh, indent=2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax_t, ax_h) = plt.subplots(1, 2, figsize=(12, 4))
        for ep, (t, f) in data.items():
            ax_t.plot(t - t[0], f - per_episode[ep]["startup_offset_n"], lw=0.8, label=f"ep {ep}")
        ax_t.set_xlabel("time (s)")
        ax_t.set_ylabel("press force − start-up offset (N)")
        ax_t.set_title("Free-space press force")
        ax_t.legend(fontsize=7)
        ax_h.hist(res, bins=100)
        ax_h.set_xlabel("press force − start-up offset (N)")
        ax_h.set_ylabel("frames")
        ax_h.set_title(f"std = {stats['std_n']:.3f} N")
        fig.tight_layout()
        fig.savefig(out_dir / "press_force_noise.png", dpi=150)
    except ImportError:
        logger.warning("matplotlib not installed; skipping plot")

    logger.info("\nWrote %s", out_dir)


if __name__ == "__main__":
    main()
