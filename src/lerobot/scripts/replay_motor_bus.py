#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Replay recorded raw motor bus data through the full torque-estimator pipeline in Rerun.

Reads a CSV recorded by ``lerobot-record-motor-bus`` and feeds each row through the
same processor chain used during live teleoperation:

    ConvertCurrentToTorque
    → ComputeSignedCurrent
    → TorqueEstimatorProcessorStep  (LPF/EKF backend, synchronous)
    → log_motor_signals_to_rerun

``TorqueEstimatorProcessorStep`` is instantiated with the same parameters you pass
here, so tuning ``--omega_min_high``, ``--ekf_Q_tau_ext``, etc. and re-running the
replay immediately shows the effect on Rerun without touching the source code or
reconnecting hardware.

IMPORTANT — time fidelity:
    The pipeline uses ``time.perf_counter()`` for filter timestamps, not the
    recorded ``elapsed_s``.  For the filter to see the same dt as the original
    recording you should replay at ``--speed=1.0`` (default).  At faster speeds
    the EMA alpha and EKF prediction step use a smaller dt than at record time,
    so the filter behaves differently.  Use ``--speed=0`` (dump-all-frames) only
    for quick visual inspection, not for quantitative filter tuning.

Example — raw signals only (estimator disabled):

    lerobot-replay-motor-bus \\
        --csv_path=motor_recordings/full_arm_slow_movement.csv \\
        --enable_torque_estimator=false

Example — LPF at real-time speed with friction calibration:

    lerobot-replay-motor-bus \\
        --csv_path=motor_recordings/full_arm_slow_movement.csv \\
        --enable_torque_estimator=true \\
        --estimation_method=lpf \\
        --robot_id=my_arm_002

Example — tune static-gate threshold and compare in Rerun:

    lerobot-replay-motor-bus \\
        --csv_path=motor_recordings/full_arm_slow_movement.csv \\
        --enable_torque_estimator=true \\
        --estimation_method=lpf \\
        --omega_min_high=0.12

Example — EKF with custom noise params:

    lerobot-replay-motor-bus \\
        --csv_path=motor_recordings/full_arm_slow_movement.csv \\
        --enable_torque_estimator=true \\
        --estimation_method=ekf \\
        --robot_id=my_arm_002 \\
        --ekf_Q_tau_ext=0.05 \\
        --ekf_Q_dq=0.03
"""

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from pprint import pformat

from lerobot.configs import parser
from lerobot.robots.so_follower.dynamics.torque_estimator_processor import TorqueEstimatorProcessorStep
from lerobot.robots.so_follower.dynamics.tcp_wrench_processor import TCPWrenchProcessorStep
from lerobot.robots.so_follower.observation_processors import (
    ComputeSignedCurrent,
    ConvertCurrentToTorque,
)
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging
from lerobot.utils.rerun_visualization import (
    init_rerun,
    log_motor_signals_to_rerun,
    send_so_arm_blueprint,
    shutdown_rerun,
)

logger = logging.getLogger(__name__)


@dataclass
class ReplayMotorBusConfig:
    # Path to the CSV file produced by lerobot-record-motor-bus.
    csv_path: str

    # Replay speed multiplier.
    #   1.0 = real-time (recommended for filter fidelity — see module docstring).
    #   2.0 = 2× faster.
    #   0.0 = as fast as possible (no sleep — filter dt will be shorter than recorded).
    speed: float = 1.0

    # ── Estimator ──────────────────────────────────────────────────────────────
    # Whether to run the TorqueEstimatorProcessorStep pipeline.
    enable_torque_estimator: bool = True
    # Backend: "ekf" (default; auto-falls back to "lpf" when CasADi is missing) or "lpf".
    estimation_method: str = "ekf"
    # Robot ID for friction calibration auto-load (falls back to sidecar robot_id when None).
    robot_id: str | None = None
    # Robot type for URDF / gear ratios (falls back to sidecar robot_type when None).
    robot_type: str | None = None

    # ── Static gate ────────────────────────────────────────────────────────────
    omega_min_high: float = 0.09   # rad/s — Schmitt-trigger upper threshold
    omega_min_low: float = 0.01    # rad/s — Schmitt-trigger lower threshold
    alpha_min: float = 0.10        # rad/s² — acceleration threshold

    # ── LPF cutoff frequencies ────────────────────────────────────────────────
    signal_cutoff_hz: float = 15.0        # velocity + current LPF (Hz)
    acceleration_cutoff_hz: float = 10.0  # FD acceleration smoother (Hz)

    # ── EKF noise params (disturbance observer: x=[q, dq, tau_motor, tau_ext]) ──
    ekf_Q_tau_ext: float = 0.01            # tau_ext (disturbance) random-walk process noise (tuned)
    ekf_Q_dq: float = 0.051
    ekf_Q_tau_motor: float = 5.0e-3        # tau_motor random-walk process noise
    ekf_R_q: float = 5.9e-7               # position measurement noise (rad²)
    ekf_R_dq: float = 0.013              # velocity measurement noise ((rad/s)²)
    ekf_R_tau_motor: float = 0.05          # tau_motor measurement noise (N·m)²
    # ── Motor current filter ──────────────────────────────────────────────────
    current_filter_cutoff_hz: float = 10.0  # Hz; 0.0 = disabled

    # ── Rerun ──────────────────────────────────────────────────────────────────
    display_ip: str | None = None
    display_port: int | None = None
    # Namespace prefix for all Rerun entity paths (e.g. "no_box").
    # Defaults to the CSV filename stem so multiple runs never overwrite each other.
    # Set to "" to use the bare "joint/..." paths (single-run mode).
    prefix: str | None = None


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_recording(csv_path: Path) -> tuple[list[dict], dict]:
    meta_path = csv_path.with_name(csv_path.stem + "_meta.json")
    meta: dict = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        logger.warning("No sidecar at %s — motor names will be inferred from CSV columns.", meta_path)

    rows: list[dict] = []
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows, meta


def _infer_motor_names(row: dict) -> list[str]:
    return [key[:-4] for key in row if key.endswith(".pos")]


# ── Main ──────────────────────────────────────────────────────────────────────

@parser.wrap()
def replay_motor_bus(cfg: ReplayMotorBusConfig):
    init_logging()
    logger.info(pformat(asdict(cfg)))

    csv_path = Path(cfg.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Recording not found: {csv_path}")

    rows, meta = _load_recording(csv_path)
    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")

    motor_names: list[str] = meta.get("motor_names") or _infer_motor_names(rows[0])
    robot_type: str = cfg.robot_type or meta.get("robot_type", "so101_follower")
    robot_id: str | None = cfg.robot_id or meta.get("robot_id")
    recorded_hz: float = float(meta.get("sample_hz", 100.0))

    logger.info(
        "Loaded %d samples at %.0f Hz, %d motors: %s",
        len(rows), recorded_hz, len(motor_names), motor_names,
    )

    # Resolve prefix: explicit flag → csv stem → bare paths
    prefix: str = cfg.prefix if cfg.prefix is not None else csv_path.stem

    # Rerun — always send blueprint so each run establishes its own namespace layout
    _fresh_rerun = init_rerun(
        session_name=f"replay_{csv_path.stem}", ip=cfg.display_ip, port=cfg.display_port
    )
    if _fresh_rerun:
        send_so_arm_blueprint(motor_names=motor_names, prefix=prefix)

    import rerun as rr

    # ── Build the same processor chain as in lerobot-teleoperate ─────────────
    convert_current = ConvertCurrentToTorque(motor_names=motor_names)
    compute_signed = ComputeSignedCurrent(motor_names=motor_names)

    estimator_step: TorqueEstimatorProcessorStep | None = None
    tcp_wrench_step: TCPWrenchProcessorStep | None = None
    if cfg.enable_torque_estimator:
        estimator_step = TorqueEstimatorProcessorStep(
            motor_names=motor_names,
            robot_type=robot_type,
            robot_id=robot_id,
            estimation_method=cfg.estimation_method,
            signal_cutoff_hz=cfg.signal_cutoff_hz,
            acceleration_cutoff_hz=cfg.acceleration_cutoff_hz,
            ekf_Q_dq=cfg.ekf_Q_dq,
            ekf_Q_tau_motor=cfg.ekf_Q_tau_motor,
            ekf_Q_tau_ext=cfg.ekf_Q_tau_ext,
            ekf_R_q=cfg.ekf_R_q,
            ekf_R_dq=cfg.ekf_R_dq,
            ekf_R_tau_motor=cfg.ekf_R_tau_motor,
            current_filter_cutoff_hz=cfg.current_filter_cutoff_hz,
            emit_model_terms=True,
        )
        tcp_wrench_step = TCPWrenchProcessorStep(motor_names=motor_names, robot_type=robot_type, robot_id=robot_id)
        logger.info(
            "Pipeline: ConvertCurrentToTorque → ComputeSignedCurrent → "
            "TorqueEstimatorProcessorStep(%s, robot_id=%s) → TCPWrenchProcessorStep",
            cfg.estimation_method, robot_id or "none",
        )
        if cfg.speed != 1.0:
            logger.warning(
                "speed=%.1f — filter timestamps are wall-clock, not recorded timestamps. "
                "Use speed=1.0 for faithful filter reproduction.",
                cfg.speed,
            )

    speed_label = f"{cfg.speed}×" if cfg.speed > 0 else "max speed"
    logger.info("Replaying %d frames at %s. Ctrl+C to stop.", len(rows), speed_label)

    try:
        for i, row in enumerate(rows):
            step_start = time.perf_counter()
            elapsed_s = row["elapsed_s"]

            # Build obs dict from CSV row — mirrors what robot.get_observation() produces
            obs: dict = {}
            for m in motor_names:
                obs[f"{m}.pos"]        = row[f"{m}.pos"]
                obs[f"{m}.vel_hw"]     = row[f"{m}.vel_hw"]
                obs[f"{m}.current_raw"] = row[f"{m}.current_raw"]
                obs[f"{m}.load_raw"]   = row[f"{m}.load_raw"]
                # vel is used as sign-inference fallback in ComputeSignedCurrent;
                # vel_hw is already in deg/s so we can use it directly.
                obs[f"{m}.vel"]        = row[f"{m}.vel_hw"]

            # Run the same processor chain as in teleoperate
            obs = convert_current.observation(obs)
            obs = compute_signed.observation(obs)
            if estimator_step is not None:
                obs = estimator_step.observation(obs)
            if tcp_wrench_step is not None:
                obs = tcp_wrench_step.observation(obs)

            # Log to Rerun with the recorded timestamp on the timeline
            rr.set_time_seconds("elapsed_s", elapsed_s)
            log_motor_signals_to_rerun(obs, motor_names, prefix=prefix)

            # Sleep to maintain the recorded rate (adjusted by speed multiplier)
            if cfg.speed > 0 and i < len(rows) - 1:
                recorded_dt = rows[i + 1]["elapsed_s"] - elapsed_s
                target_dt = recorded_dt / cfg.speed
                busy = time.perf_counter() - step_start
                to_sleep = target_dt - busy
                if to_sleep > 0:
                    time.sleep(to_sleep)

        logger.info("Replay complete.")

    except KeyboardInterrupt:
        logger.info("Replay stopped.")

    finally:
        shutdown_rerun()


def main():
    register_third_party_plugins()
    replay_motor_bus()


if __name__ == "__main__":
    main()
