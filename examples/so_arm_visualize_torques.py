#!/usr/bin/env python3

"""Visualize raw current-based torque vs dynamics-estimated torque on a recorded SO follower dataset.

This script is meant for offline analysis of recorded LeRobot datasets. It loads one episode,
extracts joint position/current/velocity signals, computes:

- raw joint torque from motor current: I_a * Kt * gear_ratio
- dynamics-estimated torque from the Pinocchio-based model

and plots both curves per motor.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.so_follower.dynamics import (
    SOArmDynamicsModel,
    TorqueEstimator,
)
from lerobot.robots.so_follower.dynamics.motor_parameters import (
    SO101_FOLLOWER_GEAR_RATIOS,
    STS3215_CURRENT_RAW_TO_mA,
    STS3215_TORQUE_CONSTANT_mNm_PER_A,
    get_torque_direction,
)

NM_TO_MNM = 1000.0

DEFAULT_MOTOR_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def _to_float(value) -> float:
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _episode_indices(dataset: LeRobotDataset, episode_index: int) -> range:
    from_idx = dataset.meta.episodes["dataset_from_index"][episode_index]
    to_idx = dataset.meta.episodes["dataset_to_index"][episode_index]
    return range(from_idx, to_idx)


def _get_motor_names(dataset: LeRobotDataset, preferred: Iterable[str]) -> list[str]:
    state_feature = dataset.features.get("observation.state", {})
    state_names = state_feature.get("names", [])
    if state_names:
        motor_names = [name.removesuffix(".pos") for name in state_names if name.endswith(".pos")]
        if motor_names:
            return motor_names

    available = set(dataset.features.keys())
    motor_names = [motor for motor in preferred if f"{motor}.pos" in available]
    if motor_names:
        return motor_names

    inferred = sorted(
        {
            key.removesuffix(".pos")
            for key in available
            if key.endswith(".pos") and key.split(".", 1)[0] in SO101_FOLLOWER_GEAR_RATIOS
        }
    )
    if not inferred:
        raise ValueError("Could not infer motor names from dataset features.")
    return inferred


def _load_velocity(samples: list[dict], positions: np.ndarray, motor_names: list[str], fps: float) -> np.ndarray:
    if all(f"{motor}.vel" in sample for sample in samples for motor in motor_names):
        return np.array(
            [[_to_float(sample[f"{motor}.vel"]) for motor in motor_names] for sample in samples],
            dtype=float,
        )

    timestamps = np.array([_to_float(sample["timestamp"]) for sample in samples], dtype=float)
    velocities = np.zeros_like(positions)
    if len(samples) < 2:
        return velocities

    dt = np.diff(timestamps)
    dt[dt <= 0] = 1.0 / fps if fps > 0 else 1e-3
    velocities[1:] = np.diff(positions, axis=0) / dt[:, None]
    velocities[0] = velocities[1]
    return velocities


def _load_acceleration(velocities: np.ndarray, timestamps: np.ndarray, fps: float) -> np.ndarray:
    accelerations = np.zeros_like(velocities)
    if len(velocities) < 2:
        return accelerations

    dt = np.diff(timestamps)
    dt[dt <= 0] = 1.0 / fps if fps > 0 else 1e-3
    accelerations[1:] = np.diff(velocities, axis=0) / dt[:, None]
    accelerations[0] = accelerations[1]
    return accelerations


def load_episode(
    dataset: LeRobotDataset,
    episode_index: int,
    motor_names: list[str],
) -> dict[str, np.ndarray]:
    indices = _episode_indices(dataset, episode_index)
    samples = [dataset[idx] for idx in indices]

    state_feature = dataset.features.get("observation.state", {})
    state_names = state_feature.get("names", [])
    state_index = {name: idx for idx, name in enumerate(state_names)}

    if state_names:
        state_vectors = np.array([np.asarray(sample["observation.state"], dtype=float) for sample in samples])
        positions = np.array(
            [[state_vectors[i, state_index[f"{motor}.pos"]] for motor in motor_names] for i in range(len(samples))],
            dtype=float,
        )
        currents = np.array(
            [
                [state_vectors[i, state_index.get(f"{motor}.current_raw", 0)] for motor in motor_names]
                for i in range(len(samples))
            ],
            dtype=float,
        )
        loads = np.array(
            [
                [state_vectors[i, state_index.get(f"{motor}.load_raw", 0)] for motor in motor_names]
                for i in range(len(samples))
            ],
            dtype=float,
        )
    else:
        positions = np.array(
            [[_to_float(sample[f"{motor}.pos"]) for motor in motor_names] for sample in samples],
            dtype=float,
        )
        currents = np.array(
            [[_to_float(sample.get(f"{motor}.current_raw", 0.0)) for motor in motor_names] for sample in samples],
            dtype=float,
        )
        loads = np.array(
            [[_to_float(sample.get(f"{motor}.load_raw", 0.0)) for motor in motor_names] for sample in samples],
            dtype=float,
        )

    timestamps = np.array([_to_float(sample["timestamp"]) for sample in samples], dtype=float)
    velocities = _load_velocity(samples, positions, motor_names, dataset.fps)
    accelerations = _load_acceleration(velocities, timestamps, dataset.fps)

    return {
        "samples": samples,
        "positions": positions,
        "currents": currents,
        "loads": loads,
        "timestamps": timestamps,
        "velocities": velocities,
        "accelerations": accelerations,
    }


def compute_torques(
    dataset: LeRobotDataset,
    episode_index: int,
    motor_names: list[str],
    calibration_path: Path | None,
    robot_type: str,
) -> dict[str, np.ndarray]:
    urdf_path = Path(__file__).parent.parent / "src" / "lerobot" / "robots" / "so_follower" / "SOARM101" / "SO101" / "so101_new_calib.urdf"
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    dynamics_model = SOArmDynamicsModel(urdf_path=urdf_path, robot_type=robot_type)

    # Calibration adapters removed; estimator uses default per-motor parameters
    estimator = TorqueEstimator(dynamics_model, motor_names)
    episode = load_episode(dataset, episode_index, motor_names)

    raw_torque = np.zeros_like(episode["currents"], dtype=float)
    signed_raw_torque = np.zeros_like(episode["currents"], dtype=float)
    tau_motor = np.zeros_like(episode["currents"], dtype=float)
    gravity = np.zeros_like(episode["currents"], dtype=float)
    viscous = np.zeros_like(episode["currents"], dtype=float)
    coriolis = np.zeros_like(episode["currents"], dtype=float)
    mddq = np.zeros_like(episode["currents"], dtype=float)
    tau_model = np.zeros_like(episode["currents"], dtype=float)
    est_torque = np.zeros_like(episode["currents"], dtype=float)

    for i in range(len(episode["positions"])):
        q = np.deg2rad(episode["positions"][i])
        dq = np.deg2rad(episode["velocities"][i])
        ddq = np.deg2rad(episode["accelerations"][i])
        current_raw = episode["currents"][i]
        load_raw = episode["loads"][i]

        # Raw torque from current, without physics compensation.
        current_ma = current_raw * STS3215_CURRENT_RAW_TO_mA
        current_a = current_ma / 1000.0
        for j, motor in enumerate(motor_names):
            joint_gear_multiplier = 1.0 / SO101_FOLLOWER_GEAR_RATIOS[motor]
            torque_direction = get_torque_direction(motor, robot_type)
            raw_torque[i, j] = (
                current_a[j] * STS3215_TORQUE_CONSTANT_mNm_PER_A * joint_gear_multiplier
            )

            # Match the sign convention used by the dataset processors:
            # prefer load sign, then velocity sign, otherwise zero.
            if load_raw[j] != 0:
                sign = 1.0 if load_raw[j] > 0 else -1.0
            elif dq[j] != 0:
                sign = 1.0 if dq[j] > 0 else -1.0
            else:
                sign = 0.0

            signed_raw_torque[i, j] = raw_torque[i, j] * sign * torque_direction

        tau_motor[i] = estimator.convert_current_to_torque(current_raw, load_raw=load_raw, dq=dq)
        gravity[i] = dynamics_model.gravity(q) * NM_TO_MNM
        viscous[i] = dynamics_model.viscous_damping(dq) * NM_TO_MNM
        coriolis[i] = dynamics_model.coriolis(q, dq) * NM_TO_MNM
        mddq[i] = (dynamics_model.inertia(q) @ ddq) * NM_TO_MNM
        tau_model[i] = mddq[i] + coriolis[i] + gravity[i] + viscous[i]
        est_torque[i] = estimator.estimate_torque(q, dq, current_raw, load_raw=load_raw)

    return {
        **episode,
        "raw_torque": raw_torque,
        "signed_raw_torque": signed_raw_torque,
        "tau_motor": tau_motor,
        "gravity": gravity,
        "viscous": viscous,
        "coriolis": coriolis,
        "mddq": mddq,
        "tau_model": tau_model,
        "estimated_torque": est_torque,
    }


def plot_torques(result: dict[str, np.ndarray], motor_names: list[str], output_dir: Path, episode_index: int) -> Path:
    timestamps = result["timestamps"]
    raw_torque = result["raw_torque"]
    signed_raw_torque = result["signed_raw_torque"]
    estimated_torque = result["estimated_torque"]

    num_motors = len(motor_names)
    fig, axes = plt.subplots(num_motors, 1, sharex=True, figsize=(14, max(2.2 * num_motors, 8)))
    if num_motors == 1:
        axes = [axes]

    for idx, motor in enumerate(motor_names):
        ax = axes[idx]
        ax.plot(timestamps, signed_raw_torque[:, idx], label="signed raw current torque", linewidth=1.4)
        ax.plot(timestamps, estimated_torque[:, idx], label="dynamics estimated torque", linewidth=1.4)
        ax.set_ylabel(f"{motor}\n[mNm]")
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"SO follower torque comparison - episode {episode_index}")
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"episode_{episode_index}_torque_comparison.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_term_breakdown(result: dict[str, np.ndarray], motor_names: list[str], output_dir: Path, episode_index: int) -> Path:
    timestamps = result["timestamps"]
    tau_motor = result["tau_motor"]
    gravity = result["gravity"]
    viscous = result["viscous"]
    coriolis = result["coriolis"]
    mddq = result["mddq"]
    tau_model = result["tau_model"]
    estimated_torque = result["estimated_torque"]

    num_motors = len(motor_names)
    fig, axes = plt.subplots(num_motors, 1, sharex=True, figsize=(15, max(2.8 * num_motors, 10)))
    if num_motors == 1:
        axes = [axes]

    for idx, motor in enumerate(motor_names):
        ax = axes[idx]
        ax.plot(timestamps, tau_motor[:, idx], label=r"$\tau_{motor}$", linewidth=1.2)
        ax.plot(timestamps, gravity[:, idx], label=r"$G(q)$", linewidth=1.0)
        ax.plot(timestamps, viscous[:, idx], label=r"$B\dot{q}$", linewidth=1.0)
        ax.plot(timestamps, coriolis[:, idx], label=r"$C(q,\dot{q})\dot{q}$", linewidth=1.0)
        ax.plot(timestamps, mddq[:, idx], label=r"$M(q)\ddot{q}$", linewidth=1.0)
        ax.plot(timestamps, tau_model[:, idx], label=r"$\tau_{model}$", linewidth=1.4, linestyle="--")
        ax.set_ylabel(f"{motor}\n[mNm]")
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(loc="upper right", ncol=2, fontsize=8)

    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"SO follower dynamics term breakdown - episode {episode_index}")
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"episode_{episode_index}_dynamics_breakdown.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def print_component_table(result: dict[str, np.ndarray], motor_names: list[str]) -> None:
    raw = result["signed_raw_torque"]
    tau_motor = result["tau_motor"]
    gravity = result["gravity"]
    viscous = result["viscous"]
    coriolis = result["coriolis"]
    mddq = result["mddq"]
    tau_model = result["tau_model"]
    est = result["estimated_torque"]

    print("\nEpisode 0 component summary [mNm]:")
    header = f"{'motor':<14} {'signed_raw_mean':>16} {'tau_motor_mean':>15} {'G_mean':>12} {'Bdq_mean':>12} {'Cdq_mean':>12} {'Mddq_mean':>12} {'tau_model_mean':>14} {'tau_est_mean':>13}"
    print(header)
    print("-" * len(header))
    for idx, motor in enumerate(motor_names):
        print(
            f"{motor:<14} "
            f"{raw[:, idx].mean():>16.2f} "
            f"{tau_motor[:, idx].mean():>15.2f} "
            f"{gravity[:, idx].mean():>12.2f} "
            f"{viscous[:, idx].mean():>12.2f} "
            f"{coriolis[:, idx].mean():>12.2f} "
            f"{mddq[:, idx].mean():>12.2f} "
            f"{tau_model[:, idx].mean():>14.2f} "
            f"{est[:, idx].mean():>13.2f}"
        )

    residual = tau_motor - tau_model
    print("\nResiduals (tau_motor - tau_model) [mNm]:")
    for idx, motor in enumerate(motor_names):
        series = residual[:, idx]
        print(
            f"{motor:<14} mean={series.mean():>10.2f}  rmse={np.sqrt(np.mean(series ** 2)):>10.2f}  "
            f"p95={np.percentile(np.abs(series), 95):>10.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="LeRobot dataset repo id")
    parser.add_argument("--episode-index", type=int, default=0, help="Episode index to visualize")
    parser.add_argument("--root", type=Path, default=None, help="Local dataset root")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/torque_plots"), help="Where to save the plot")
    parser.add_argument(
        "--calibration-path",
        type=Path,
        default=None,
        help="Optional calibration JSON (adapter support removed; ignored)",
    )
    parser.add_argument("--robot-type", default="so101_follower", choices=["so101_follower", "so101_leader"])
    parser.add_argument(
        "--motor-names",
        nargs="*",
        default=None,
        help="Override motor order if the dataset uses custom names",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Also save a full dynamics-term breakdown plot per joint.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = LeRobotDataset(args.repo_id, root=args.root)
    motor_names = _get_motor_names(dataset, args.motor_names or DEFAULT_MOTOR_NAMES)

    result = compute_torques(
        dataset=dataset,
        episode_index=args.episode_index,
        motor_names=motor_names,
        calibration_path=args.calibration_path,
        robot_type=args.robot_type,
    )

    output_path = plot_torques(result, motor_names, args.output_dir, args.episode_index)
    print(f"Saved plot to {output_path}")
    if args.breakdown:
        breakdown_path = plot_term_breakdown(result, motor_names, args.output_dir, args.episode_index)
        print(f"Saved breakdown plot to {breakdown_path}")
    print_component_table(result, motor_names)
    print("Sign convention: raw torque sign is inferred from load_raw, then velocity, matching the dataset processors.")

    # Print a compact numerical summary for quick inspection.
    for idx, motor in enumerate(motor_names):
        raw = result["signed_raw_torque"][:, idx]
        est = result["estimated_torque"][:, idx]
        err = est - raw
        print(
            f"{motor}: signed_raw_mean={raw.mean():.4f} mNm, est_mean={est.mean():.4f} mNm, "
            f"rmse={np.sqrt(np.mean(err ** 2)):.4f} mNm"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
