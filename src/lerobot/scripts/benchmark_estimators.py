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
Benchmark multiple torque-estimator backends on a recorded CSV.

Runs each available backend (LPF, EKF, and any future additions) through the
same recorded data with identical inputs, then prints a per-joint metrics table
and optionally visualises each backend in Rerun under separate namespaced paths
for side-by-side comparison.

Backends are called **directly** with ``t=elapsed_s`` from the recording —
not through TorqueEstimatorProcessorStep — so comparison is deterministic and
independent of wall-clock rate.

Metrics computed per estimator per joint:
  tau_ext_rms      — RMS of τ_ext over all samples (expect ≈ 0 without disturbance)
  tau_ext_std      — std of τ_ext (noise floor)
  residual_rms     — RMS of (τ_motor − τ_model)

Rerun layout (when --visualize=true):
    lpf/joint/{motor}/estimated/tau_ext
    lpf/joint/{motor}/model/tau_motor
    ekf/joint/{motor}/estimated/tau_ext
    ekf/joint/{motor}/model/tau_motor
  ...

Example — compare LPF vs EKF:

    lerobot-benchmark-estimators \\
        --csv_path=motor_recordings/full_arm_slow_movement.csv \\
        --robot_id=my_arm_002 \\
        --visualize=true

Example — only LPF with custom cutoff:

    lerobot-benchmark-estimators \\
        --csv_path=motor_recordings/full_arm_slow_movement.csv \\
        --methods=lpf \\
        --signal_cutoff_hz=10.0

Example — EKF with tighter process noise:

    lerobot-benchmark-estimators \\
        --csv_path=motor_recordings/full_arm_slow_movement.csv \\
        --methods=ekf \\
        --ekf_Q_tau_ext=0.005
"""

import csv
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from pprint import pformat
from typing import Any, Callable

import numpy as np

from lerobot.configs import parser
from lerobot.robots.so_follower.dynamics.tcp_wrench_processor import TCPWrenchProcessorStep
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)


_PREFERRED_MOTOR_ORDER = [
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "shoulder_pan",
    "wrist_roll",
    "gripper",
]


def _order_motor_names(motor_names: list[str]) -> list[str]:
    ordered = [motor for motor in _PREFERRED_MOTOR_ORDER if motor in motor_names]
    ordered.extend(motor for motor in motor_names if motor not in ordered)
    return ordered


@dataclass
class BenchmarkEstimatorsConfig:
    # Path to the CSV produced by lerobot-record-motor-bus (single recording).
    csv_path: str = ""

    # Comma-separated list of CSV paths for multi-recording comparison.
    # When set, overrides csv_path. Each CSV is logged under its filename stem.
    # Example: --csv_paths=motor_recordings/no_box.csv,motor_recordings/heavy_box.csv
    csv_paths: str = ""

    # Robot identifiers (fall back to JSON sidecar when None).
    robot_id: str | None = None
    robot_type: str | None = None

    # Comma-separated list of backends to run. "all" = all available.
    methods: str = "all"

    # ── LPF cutoffs ───────────────────────────────────────────────────────────
    signal_cutoff_hz: float = 15.0        # velocity + current
    acceleration_cutoff_hz: float = 10.0  # FD acceleration smoother

    # ── EKF noise params (disturbance observer: x=[q, dq, tau_motor, tau_ext]) ──
    ekf_Q_tau_ext: float = 0.01
    ekf_Q_dq: float = 0.051
    ekf_Q_tau_motor: float = 5.0e-3
    ekf_R_q: float = 5.9e-7
    ekf_R_dq: float = 0.013
    ekf_R_tau_motor: float = 0.05

    # ── Current pre-filter (applied before each backend call) ────────────────
    current_filter_cutoff_hz: float =1.0  # Hz; LPF-only current filter, 0.0 = disabled

    # ── Rerun ─────────────────────────────────────────────────────────────────
    visualize: bool = False
    display_ip: str | None = None
    display_port: int | None = None


# ── CSV loading (shared with replay_motor_bus) ────────────────────────────────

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


# ── Backend factory ───────────────────────────────────────────────────────────

def _build_lpf_backend(
    motor_names: list[str],
    robot_type: str,
    robot_id: str | None,
    cfg: BenchmarkEstimatorsConfig,
) -> Any:
    from lerobot.robots.so_follower.dynamics.dynamics_matrices import (
        SOArmDynamicsModel,
        get_default_urdf_path,
    )
    from lerobot.robots.so_follower.dynamics.lpf_state_estimator import LPFEstimator

    urdf_path = get_default_urdf_path(robot_type)
    dynamics_model = SOArmDynamicsModel(
        urdf_path=urdf_path,
        robot_type=robot_type,
        use_symbolic=False,
        base_dir=urdf_path.parent,
    )
    return LPFEstimator(
        dynamics_model=dynamics_model,
        motor_names=motor_names,
        robot_type=robot_type,
        robot_id=robot_id,
        velocity_filter_cutoff_hz=cfg.signal_cutoff_hz,
        current_filter_cutoff_hz=cfg.current_filter_cutoff_hz,
        acceleration_filter_cutoff_hz=cfg.acceleration_cutoff_hz,
    )


def _build_ekf_backend(
    motor_names: list[str],
    robot_type: str,
    robot_id: str | None,
    cfg: BenchmarkEstimatorsConfig,
) -> Any:
    from lerobot.robots.so_follower.dynamics.dynamics_matrices import (
        SOArmDynamicsModel,
        get_default_urdf_path,
    )
    from lerobot.robots.so_follower.dynamics.ekf_state_estimator import EKFConfig, EKFEstimator

    urdf_path = get_default_urdf_path(robot_type)
    dynamics_model = SOArmDynamicsModel(
        urdf_path=urdf_path,
        robot_type=robot_type,
        use_symbolic=True,
        base_dir=urdf_path.parent,
    )
    ekf_cfg = EKFConfig(
        Q_dq=cfg.ekf_Q_dq,
        Q_tau_motor=cfg.ekf_Q_tau_motor,
        Q_tau_ext=cfg.ekf_Q_tau_ext,
        R_q=cfg.ekf_R_q,
        R_dq=cfg.ekf_R_dq,
        R_tau_motor=cfg.ekf_R_tau_motor,
    )
    return EKFEstimator(
        dynamics_model=dynamics_model,
        motor_names=motor_names,
        robot_type=robot_type,
        robot_id=robot_id,
        ekf_config=ekf_cfg,
    )


# Registry: add new backends here (e.g. "ukf": _build_ukf_backend).
_BACKEND_REGISTRY: dict[str, Callable] = {
    "lpf": _build_lpf_backend,
    "ekf": _build_ekf_backend,
}


# ── Metrics ───────────────────────────────────────────────────────────────────

def _compute_metrics(
    tau_ext_arr: np.ndarray,      # (T, n_joints)
    tau_motor_arr: np.ndarray,    # (T, n_joints)
    tau_model_arr: np.ndarray,    # (T, n_joints)
) -> dict[str, np.ndarray]:
    residual = tau_motor_arr - tau_model_arr

    tau_ext_rms = np.sqrt(np.mean(tau_ext_arr ** 2, axis=0))
    tau_ext_std = np.std(tau_ext_arr, axis=0)
    residual_rms = np.sqrt(np.mean(residual ** 2, axis=0))

    return {
        "tau_ext_rms": tau_ext_rms,
        "tau_ext_std": tau_ext_std,
        "residual_rms": residual_rms,
    }


# ── Rerun logging ─────────────────────────────────────────────────────────────

def _log_to_rerun(
    method: str,
    motor_names: list[str],
    motor_index_by_name: dict[str, int],
    result: Any,
    tcp_wrench: np.ndarray | None,
    prefix: str = "",
    wrench_obs: dict | None = None,
) -> None:
    import rerun as rr

    p = f"{prefix}/" if prefix else ""

    for m in motor_names:
        src_idx = motor_index_by_name[m]
        base = f"{p}{method}/joint/{m}"
        rr.log(f"{p}{method}/tau_ext/{m}/tau_ext", rr.Scalars(float(result.tau_ext[src_idx])))
        rr.log(f"{base}/model/tau_motor",    rr.Scalars(float(result.tau_motor[src_idx])))
        rr.log(f"{base}/model/tau_model",    rr.Scalars(float(result.tau_model[src_idx])))
        rr.log(f"{base}/model/tau_inertial", rr.Scalars(float(result.tau_inertial[src_idx])))
        rr.log(f"{base}/model/tau_gravity",  rr.Scalars(float(result.tau_gravity[src_idx])))
        rr.log(f"{base}/model/tau_friction", rr.Scalars(float(result.tau_friction[src_idx])))
        rr.log(f"{base}/model/tau_coriolis", rr.Scalars(float(result.tau_coriolis[src_idx])))

    if tcp_wrench is not None:
        leaf = f"{prefix}/{method}" if prefix else method
        for component, value in zip(("fx", "fy", "fz", "tx", "ty", "tz"), tcp_wrench):
            # Path: tcp_wrench/{component}/{prefix}/{method}
            # origin="tcp_wrench/{component}" auto-shows all children.
            rr.log(f"tcp_wrench/{component}/{leaf}", rr.Scalars(float(value)))

    if wrench_obs is not None:
        leaf = f"{prefix}/{method}" if prefix else method
        for sig in ("tau_ext", "q", "dq"):
            key = f"hpi/gripper/{sig}"
            if key in wrench_obs:
                rr.log(f"hpi/gripper/{sig}/{leaf}", rr.Scalars(float(wrench_obs[key])))


def _make_benchmark_blueprint(
    motor_names: list[str],
    methods: list[str],
    csv_prefixes: list[str] | None = None,
):
    """Build a Rerun blueprint for the benchmark viewer.

    Single CSV: one column per method, rows = joints + tau_ext panel.
    Multiple CSVs: one panel per joint, each panel overlays all csv_prefixes.
    """
    import rerun as rr
    import rerun.blueprint as rrb

    hidden = rr.DescribedComponentBatch(
        rr.components.Visible([False]),
        rr.ComponentDescriptor("rerun.components.Visible"),
    )
    shown = rr.DescribedComponentBatch(
        rr.components.Visible([True]),
        rr.ComponentDescriptor("rerun.components.Visible"),
    )

    ordered_motors = _order_motor_names(motor_names)
    prefixes = csv_prefixes or [""]

    if len(prefixes) > 1:
        # ── Multi-CSV layout ──────────────────────────────────────────────────
        # Forces (fx,fy,fz) stacked left, torques (tx,ty,tz) stacked right.
        # Gripper HPI panels in a horizontal strip below.
        main_view = rrb.Vertical(
            rrb.Grid(
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="tcp_wrench/fx", name="fx"),
                    rrb.TimeSeriesView(origin="tcp_wrench/fy", name="fy"),
                    rrb.TimeSeriesView(origin="tcp_wrench/fz", name="fz"),
                ),
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="tcp_wrench/tx", name="tx"),
                    rrb.TimeSeriesView(origin="tcp_wrench/ty", name="ty"),
                    rrb.TimeSeriesView(origin="tcp_wrench/tz", name="tz"),
                ),
                grid_columns=2,
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(origin="hpi/gripper/tau_ext", name="Gripper τ_ext"),
                rrb.TimeSeriesView(origin="hpi/gripper/q",       name="Gripper q (rad)"),
                rrb.TimeSeriesView(origin="hpi/gripper/dq",      name="Gripper dq (rad/s)"),
            ),
            row_shares=[3, 1],
        )
    else:
        # ── Single-CSV layout: one column per method ──────────────────────────
        p = f"{prefixes[0]}/" if prefixes[0] else ""

        def _make_joint_view(method: str, motor: str) -> Any:
            origin = f"{p}{method}/joint/{motor}"
            return rrb.TimeSeriesView(
                origin=origin,
                name=motor.replace("_", " ").title(),
                defaults=[hidden],
                overrides={
                    f"{origin}/model/tau_motor": [shown],
                    f"{origin}/model/tau_model":  [shown],
                },
            )

        method_views = []
        for method in methods:
            joint_stack = rrb.Vertical(*[_make_joint_view(method, m) for m in ordered_motors])
            tau_ext_view = rrb.TimeSeriesView(
                origin=f"{p}{method}/tau_ext",
                name=f"{method.upper()} τ_ext",
                defaults=[hidden],
                overrides={f"{p}{method}/tau_ext/{m}/tau_ext": [shown] for m in ordered_motors},
            )
            tcp_view = rrb.TimeSeriesView(
                origin="tcp_wrench",
                name=f"{method.upper()} TCP Wrench",
            )
            hpi_view = rrb.TimeSeriesView(
                origin="hpi/gripper",
                name="HPI Gripper",
            )
            method_views.append(rrb.Vertical(
                joint_stack, tau_ext_view,
                rrb.Horizontal(tcp_view, hpi_view),
                row_shares=[6, 2, 2],
            ))

        main_view = method_views[0] if len(method_views) == 1 else rrb.Grid(*method_views, grid_columns=2)

    return rrb.Blueprint(
        main_view,
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )


# ── Table printer ─────────────────────────────────────────────────────────────

def _print_table(
    results: dict[str, dict[str, np.ndarray]],
    motor_names: list[str],
) -> None:
    if "lpf" not in results or "ekf" not in results:
        logger.warning("Expected both lpf and ekf results to build comparison table; got %s", list(results))
        return

    metric_blocks = [
        ("tau_ext_rms", "τ_ext RMS", "N·m"),
        ("tau_ext_std", "τ_ext std", "N·m"),
        ("residual_rms", "residual RMS", "N·m"),
    ]

    def _format_value(metric_key: str, value: float) -> str:
        return f"{value:.4f} N·m"

    for metric_key, metric_title, _unit in metric_blocks:
        print()
        print(metric_title)
        print("LPF | EKF | \u0394 (EKF-LPF)")
        for motor_idx, motor_name in enumerate(motor_names):
            lpf_value = float(results["lpf"][metric_key][motor_idx])
            ekf_value = float(results["ekf"][metric_key][motor_idx])
            delta_value = ekf_value - lpf_value
            print(
                f"{motor_name:<16} "
                f"{_format_value(metric_key, lpf_value):>12} | "
                f"{_format_value(metric_key, ekf_value):>12} | "
                f"{_format_value(metric_key, delta_value):>12}"
            )
        print()


# ── Main ──────────────────────────────────────────────────────────────────────

def _run_one_csv(
    csv_path: Path,
    csv_prefix: str,
    motor_names: list[str],
    backends: dict[str, Any],
    tcp_wrench_processors: dict[str, Any],
    ordered_motor_names: list[str],
    motor_index_by_name: dict[str, int],
    visualize: bool,
) -> dict[str, dict[str, np.ndarray]]:
    """Process one CSV through all backends. Returns metrics dict."""
    rows, _ = _load_recording(csv_path)
    if not rows:
        logger.warning("CSV is empty: %s — skipping.", csv_path)
        return {}

    # Reset all backends so each CSV starts from a clean state
    for backend in backends.values():
        if hasattr(backend, "reset"):
            backend.reset()

    accumulators: dict[str, dict[str, list]] = {
        method: {"tau_ext": [], "tau_motor": [], "tau_model": []}
        for method in backends
    }

    if visualize:
        import rerun as rr

    logger.info("  %s: %d frames, prefix='%s'", csv_path.name, len(rows), csv_prefix)

    for row in rows:
        t = row["elapsed_s"]
        q     = np.deg2rad(np.array([row[f"{m}.pos"]     for m in motor_names]))
        dq_hw = np.deg2rad(np.array([row[f"{m}.vel_hw"]  for m in motor_names]))
        i_raw = np.array([
            row.get(f"{m}.current_raw_signed", row.get(f"{m}.current_raw", 0.0))
            for m in motor_names
        ])
        load  = np.array([row.get(f"{m}.load_raw", 0.0) for m in motor_names])

        if visualize:
            rr.set_time_seconds("elapsed_s", t)

        for method, backend in backends.items():
            try:
                result = backend.step(q=q, dq_hw=dq_hw, i_motor_raw=i_raw, load_raw=load, t=t)
            except Exception:
                logger.exception("%s backend step failed at t=%.3f", method, t)
                continue

            acc = accumulators[method]
            acc["tau_ext"].append(result.tau_ext.copy())
            acc["tau_motor"].append(result.tau_motor.copy())
            acc["tau_model"].append(result.tau_model.copy())

            tcp_wrench = None
            tcp_obs_out = None
            tcp_proc = tcp_wrench_processors.get(method)
            if tcp_proc is not None and getattr(tcp_proc, "_initialized", False):
                wrench_obs: dict = {
                    f"{motor}.pos": float(np.rad2deg(q[motor_index_by_name[motor]]))
                    for motor in motor_names
                }
                wrench_obs.update({
                    f"{motor}.estimated/tau_ext": float(result.tau_ext[motor_index_by_name[motor]])
                    for motor in motor_names
                })
                # Add velocity for gripper dq HPI signal (vel_hw is deg/s in obs convention)
                for motor in motor_names:
                    wrench_obs[f"{motor}.vel_hw"] = float(row[f"{motor}.vel_hw"])
                tcp_obs_out = tcp_proc.observation(wrench_obs)
                tcp_wrench = np.array([
                    float(tcp_obs_out.get(f"tcp/wrench/{c}", 0.0))
                    for c in ("fx", "fy", "fz", "tx", "ty", "tz")
                ])

            if visualize:
                _log_to_rerun(
                    method, ordered_motor_names, motor_index_by_name, result, tcp_wrench,
                    prefix=csv_prefix, wrench_obs=tcp_obs_out,
                )

    metrics: dict[str, dict[str, np.ndarray]] = {}
    for method, acc in accumulators.items():
        if acc["tau_ext"]:
            metrics[method] = _compute_metrics(
                tau_ext_arr=np.array(acc["tau_ext"]),
                tau_motor_arr=np.array(acc["tau_motor"]),
                tau_model_arr=np.array(acc["tau_model"]),
            )
    return metrics


@parser.wrap()
def benchmark_estimators(cfg: BenchmarkEstimatorsConfig):
    init_logging()
    logger.info(pformat(asdict(cfg)))

    # Resolve CSV list — csv_paths (comma-separated) takes priority over csv_path
    if cfg.csv_paths.strip():
        all_paths = [Path(p.strip()) for p in cfg.csv_paths.split(",") if p.strip()]
    elif cfg.csv_path.strip():
        all_paths = [Path(cfg.csv_path.strip())]
    else:
        raise ValueError("Provide --csv_path (single) or --csv_paths (comma-separated).")

    for p in all_paths:
        if not p.exists():
            raise FileNotFoundError(f"Recording not found: {p}")

    # Use the first CSV to determine motor layout and robot metadata
    first_rows, first_meta = _load_recording(all_paths[0])
    if not first_rows:
        raise ValueError(f"CSV is empty: {all_paths[0]}")

    motor_names: list[str] = first_meta.get("motor_names") or _infer_motor_names(first_rows[0])
    robot_type: str = cfg.robot_type or first_meta.get("robot_type", "so101_follower")
    robot_id: str | None = cfg.robot_id or first_meta.get("robot_id")
    n = len(motor_names)

    logger.info(
        "%d CSV(s), %d motors: %s  robot_type=%s  robot_id=%s",
        len(all_paths), n, motor_names, robot_type, robot_id or "none",
    )

    # Resolve which methods to run
    if cfg.methods.strip().lower() == "all":
        requested = list(_BACKEND_REGISTRY.keys())
    else:
        requested = [m.strip() for m in cfg.methods.split(",") if m.strip()]
    unknown = [m for m in requested if m not in _BACKEND_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Available: {list(_BACKEND_REGISTRY.keys())}")

    # Build backends ONCE — expensive for EKF (CasADi compilation)
    backends: dict[str, Any] = {}
    tcp_wrench_processors: dict[str, Any] = {}
    for method in requested:
        logger.info("Building %s backend ...", method.upper())
        try:
            backends[method] = _BACKEND_REGISTRY[method](motor_names, robot_type, robot_id, cfg)
            tcp_wrench_processors[method] = TCPWrenchProcessorStep(
                motor_names=motor_names,
                robot_type=robot_type,
            )
            logger.info("✅ %s ready", method.upper())
        except ImportError as e:
            logger.warning("Skipping %s — missing dependency: %s", method.upper(), e)
        except Exception as e:
            logger.warning("Skipping %s — init error: %s", method.upper(), e)

    if not backends:
        raise RuntimeError("No backends could be initialised.")

    csv_prefixes = [p.stem for p in all_paths]
    ordered_motor_names = _order_motor_names(motor_names)
    motor_index_by_name = {motor: idx for idx, motor in enumerate(motor_names)}

    # Rerun setup
    if cfg.visualize:
        from lerobot.utils.visualization_utils import init_rerun, shutdown_rerun
        init_rerun(
            session_name=f"benchmark_{'_vs_'.join(csv_prefixes[:2])}",
            ip=cfg.display_ip,
            port=cfg.display_port,
        )
        import rerun as rr
        rr.send_blueprint(_make_benchmark_blueprint(motor_names, list(backends.keys()), csv_prefixes))

    # Process each CSV sequentially — backends are reset between runs
    logger.info("Processing %d CSV(s) with %d backend(s) ...", len(all_paths), len(backends))
    for csv_path, csv_prefix in zip(all_paths, csv_prefixes):
        metrics = _run_one_csv(
            csv_path=csv_path,
            csv_prefix=csv_prefix,
            motor_names=motor_names,
            backends=backends,
            tcp_wrench_processors=tcp_wrench_processors,
            ordered_motor_names=ordered_motor_names,
            motor_index_by_name=motor_index_by_name,
            visualize=cfg.visualize,
        )
        print(f"\n{'='*60}\n  {csv_path.name}\n{'='*60}")
        _print_table(metrics, motor_names)

    if cfg.visualize:
        from lerobot.utils.visualization_utils import shutdown_rerun
        shutdown_rerun()


def main():
    register_third_party_plugins()
    benchmark_estimators()


if __name__ == "__main__":
    main()
