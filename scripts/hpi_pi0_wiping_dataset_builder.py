#!/usr/bin/env python3
"""Build pi0-format wiping datasets from V1/V2 wiping-variant datasets (fast: no video re-encoding).

Adapted from `hpi_pi0_dataset_builder.py` (pi0_hpi, E012) for the wiping task — same
mechanism, different source tree (`wiping_variants/` instead of `variants/`) and repo_id
prefixes (`hpi_wiping_*` instead of `hpi_boxes_*`).

V1 (12D: pos6+tau6) → pi0_format/wiping_tau_joint  (torque_dim=6)
V2 (15D: pos6+hpi9) → pi0_format/wiping_hpi        (torque_dim=9)

New features per frame:
  observation.state          (6,)        joint positions only
  observation.torque_history (D,)        current-frame torque (H=1)
  observation.future_torques (50, D)     next CHUNK_SIZE torque frames (last-frame-padded)

Videos are symlinked from the source dataset — no re-encoding.
Task strings: ang:top / ang:front / ang:* specifiers stripped (none expected for wiping,
clean_task is a no-op passthrough in that case).
"""

import copy
import json
import os
import shutil
import time
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path

CHUNK_SIZE = 50
BASE = Path(os.path.expanduser("~/datasets/hpi_experiment"))
SRC_SUBDIR = "wiping_variants"
SRC_REPO_PREFIX = "hpi_wiping"
DST_NAME_PREFIX = "wiping"

POS_NAMES = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
]
TAU_NAMES_6 = [
    "shoulder_pan.tau_ext", "shoulder_lift.tau_ext", "elbow_flex.tau_ext",
    "wrist_flex.tau_ext", "wrist_roll.tau_ext", "gripper.tau_ext",
]
HPI_NAMES_9 = [
    "gripper.tau_ext", "gripper.pos_rad", "gripper.vel_rad",
    "tcp.fx", "tcp.fy", "tcp.fz", "tcp.tx", "tcp.ty", "tcp.tz",
]


def clean_task(task: str) -> str:
    """Strip angle specifier from task string, keep weight token (no-op if absent)."""
    import re
    return re.sub(r"\s+ang:\S+", "", task).strip()


def build_future_torques(torques: np.ndarray) -> np.ndarray:
    """Return (N, CHUNK_SIZE, D) future-torque array with last-frame padding."""
    N, D = torques.shape
    future = np.empty((N, CHUNK_SIZE, D), dtype=np.float32)
    for i in range(N):
        tail = torques[i + 1 : i + 1 + CHUNK_SIZE]
        pad_len = CHUNK_SIZE - len(tail)
        if pad_len > 0:
            pad = np.tile(torques[N - 1], (pad_len, 1))
            future[i] = np.concatenate([tail, pad], axis=0)
        else:
            future[i] = tail
    return future


def patch_info_json(dst_root: Path, src_info: dict, torque_dim: int, torque_names: list):
    """Write updated info.json: replace state feature, add torque features, keep video info."""
    info = copy.deepcopy(src_info)
    feats = info["features"]

    # Replace observation.state (6D pos only)
    feats["observation.state"] = {
        "dtype": "float32",
        "shape": [6],
        "names": POS_NAMES,
    }

    # Add torque features
    feats["observation.torque_history"] = {
        "dtype": "float32",
        "shape": [torque_dim],
        "names": torque_names,
    }
    feats["observation.future_torques"] = {
        "dtype": "float32",
        "shape": [CHUNK_SIZE, torque_dim],
        "names": None,
    }

    with open(dst_root / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=2)


def patch_tasks_parquet(dst_root: Path, src_tasks):
    """Write tasks parquet with ang:* specifiers removed."""
    import pyarrow as pa
    tasks_dict = src_tasks.to_pydict()
    clean = [clean_task(t) for t in tasks_dict["task"]]
    new_tbl = pa.table({"task_index": tasks_dict["task_index"], "task": clean})
    pq.write_table(new_tbl, dst_root / "meta" / "tasks.parquet")


def build_dataset(src_variant: str, dst_name: str, torque_dim: int, torque_names: list):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src_root = BASE / SRC_SUBDIR / src_variant
    dst_root = BASE / "pi0_format" / dst_name

    src = LeRobotDataset(f"ecappiell/{SRC_REPO_PREFIX}_{src_variant}", root=src_root)

    # Features without video keys — video meta is patched afterward
    features = {
        "action": src.meta.features["action"],
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": POS_NAMES,
        },
        "observation.torque_history": {
            "dtype": "float32",
            "shape": (torque_dim,),
            "names": torque_names,
        },
        "observation.future_torques": {
            "dtype": "float32",
            "shape": (CHUNK_SIZE, torque_dim),
            "names": None,
        },
    }

    repo_id = f"ecappiell/hpi_pi0_{dst_name}"
    dst = LeRobotDataset.create(
        repo_id=repo_id,
        fps=30,
        features=features,
        root=str(dst_root),
        use_videos=False,
    )

    t0 = time.time()
    for ep_idx in range(src.num_episodes):
        ep_meta = src.meta.episodes[ep_idx]
        ep_from = ep_meta["dataset_from_index"]
        ep_to = ep_meta["dataset_to_index"]
        N = ep_to - ep_from

        # Load state + action from parquet (vectorised)
        ep_slice = src.hf_dataset.select(range(ep_from, ep_to))
        states = np.array(ep_slice["observation.state"])   # (N, 6+D)
        actions = np.array(ep_slice["action"])             # (N, 6)

        pos6 = states[:, :6].astype(np.float32)
        torques = states[:, 6:].astype(np.float32)        # (N, D)
        future_torques = build_future_torques(torques)     # (N, 50, D)

        task = clean_task(ep_meta["tasks"][0])

        for i in range(N):
            dst.add_frame({
                "task": task,
                "observation.state": pos6[i],
                "observation.torque_history": torques[i],
                "observation.future_torques": future_torques[i],
                "action": actions[i],
            })

        dst.save_episode()
        elapsed = time.time() - t0
        rate = (ep_idx + 1) / elapsed
        remaining = (src.num_episodes - ep_idx - 1) / rate if rate > 0 else 0
        print(
            f"  [{src_variant}→{dst_name}] ep {ep_idx+1:3d}/{src.num_episodes}"
            f"  N={N:4d}  {elapsed:.1f}s elapsed  ~{remaining:.0f}s left",
            flush=True,
        )

    dst.finalize()
    print(f"  [{dst_name}] finalize done ({time.time()-t0:.1f}s)")

    # ── Patch meta: add video features + clean tasks ───────────────────────
    src_info = json.loads((src_root / "meta" / "info.json").read_text())
    patch_info_json(dst_root, src_info, torque_dim, torque_names)

    src_tasks = pq.read_table(src_root / "meta" / "tasks.parquet")
    patch_tasks_parquet(dst_root, src_tasks)

    # ── Patch episodes parquet: merge video columns from source ────────────
    import pyarrow as pa
    import pyarrow.compute as pc

    src_ep = pq.read_table(
        src_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    dst_ep_path = dst_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    dst_ep = pq.read_table(dst_ep_path)

    # Columns to copy from source (video references only — stats stay dst-computed)
    video_cols = [c for c in src_ep.schema.names if c.startswith("videos/")]
    for col in video_cols:
        dst_ep = dst_ep.append_column(col, src_ep.column(col))

    # Clean task strings in episodes parquet
    task_map = dict(zip(src_tasks["task_index"].to_pylist(), src_tasks["task"].to_pylist()))
    clean_tasks_col = pa.array(
        [[clean_task(t) for t in ep] for ep in dst_ep["tasks"].to_pylist()]
    )
    dst_ep = dst_ep.set_column(
        dst_ep.schema.get_field_index("tasks"), "tasks", clean_tasks_col
    )

    pq.write_table(dst_ep, dst_ep_path)

    # ── Symlink videos directory from source ──────────────────────────────
    dst_videos = dst_root / "videos"
    if dst_videos.exists() or dst_videos.is_symlink():
        dst_videos.unlink() if dst_videos.is_symlink() else shutil.rmtree(dst_videos)
    dst_videos.symlink_to(src_root / "videos")
    print(f"  [{dst_name}] videos symlinked → {src_root / 'videos'}")

    total = time.time() - t0
    print(f"Done {dst_name}: {dst_root}  ({total:.1f}s total)\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=["tau_joint", "hpi", "both"],
        default="both",
        help="Which pi0-format dataset to build",
    )
    args = parser.parse_args()

    if args.variant in ("tau_joint", "both"):
        print(f"=== Building {DST_NAME_PREFIX}_tau_joint (V1 → 6D torque) ===")
        build_dataset("V1", f"{DST_NAME_PREFIX}_tau_joint", 6, TAU_NAMES_6)

    if args.variant in ("hpi", "both"):
        print(f"=== Building {DST_NAME_PREFIX}_hpi (V2 → 9D HPI) ===")
        build_dataset("V2", f"{DST_NAME_PREFIX}_hpi", 9, HPI_NAMES_9)
