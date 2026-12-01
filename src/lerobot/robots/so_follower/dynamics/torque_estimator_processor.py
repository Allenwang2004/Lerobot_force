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
Torque estimator processor step — backend selector and signal router.

Selects between LPF and EKF backends via ``estimation_method``. The selected
backend steps synchronously on the control loop (one estimator step per new
measurement). The state-smoother EKF already produces a smooth signal from the
filter itself, so no background oversampling thread is needed.

Published signal namespaces (per motor ``{m}``):

  raw       {m}/raw/pos, vel_hw, current, load, current_signed
  filtered  {m}/filtered/vel_rad, current
    model     {m}/model/tau_gravity, tau_friction, tau_coriolis,
                                                tau_inertial, tau_motor, tau_model
    estimated {m}/estimated/tau_ext, static
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    ObservationProcessorStep,
    ProcessorStepRegistry,
    RobotObservation,
)

from .dynamics_matrices import SOArmDynamicsModel, get_default_urdf_path
from .ekf_state_estimator import EKFConfig, EKFEstimator
from .lpf_state_estimator import LPFEstimator


logger = logging.getLogger(__name__)

_SO_MOTOR_ORDERED = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def get_so_motor_names(robot: Any) -> list[str]:
    """Return SO arm motor names if robot has all features needed by the torque pipeline, else []."""
    features = getattr(robot, "observation_features", {})
    names = [m for m in _SO_MOTOR_ORDERED if f"{m}.pos" in features]
    if not names:
        return []
    if not all(f"{m}.current_raw" in features and f"{m}.load_raw" in features for m in names):
        return []
    return names


def make_so_torque_pipeline_steps(
    motor_names: list[str],
    robot_type: str,
    robot_id: str | None,
    estimation_method: str = "ekf",
    use_codegen: bool = False,
    contact_on_threshold_n: float | None = None,
    contact_off_threshold_n: float | None = None,
    press_axis_sign: float = 1.0,
    use_static_gate: bool | None = None,
) -> list:
    """Return the SO arm torque estimation pipeline steps (ready to append to a processor).

    When ``contact_on_threshold_n`` is set, a ``ContactDetectorProcessorStep`` is
    appended after the TCP wrench step. ``contact_off_threshold_n`` defaults to half
    of the on threshold. ``use_static_gate`` overrides the static-friction gate
    (None = auto from the friction calibration, see ``_resolve_static_gate``).
    """
    from lerobot.robots.so_follower.dynamics.tcp_wrench_processor import TCPWrenchProcessorStep
    from lerobot.robots.so_follower.observation_processors import (
        ComputeSignedCurrent,
        ComputeVelocity,
        ConvertCurrentToTorque,
    )
    steps = [
        ComputeVelocity(motor_names=motor_names),
        ConvertCurrentToTorque(motor_names=motor_names),
        ComputeSignedCurrent(motor_names=motor_names),
        TorqueEstimatorProcessorStep(
            motor_names=motor_names,
            robot_type=robot_type,
            robot_id=robot_id,
            estimation_method=estimation_method,
            use_codegen=use_codegen,
            use_static_gate=use_static_gate,
        ),
        TCPWrenchProcessorStep(
            motor_names=motor_names,
            robot_type=robot_type,
            robot_id=robot_id,
            press_axis_sign=press_axis_sign,
        ),
    ]
    if contact_on_threshold_n is not None:
        from lerobot.robots.so_follower.dynamics.contact_detector import ContactDetectorProcessorStep

        off = contact_off_threshold_n if contact_off_threshold_n is not None else 0.5 * contact_on_threshold_n
        steps.append(ContactDetectorProcessorStep(on_threshold_n=contact_on_threshold_n, off_threshold_n=off))
    return steps


@ProcessorStepRegistry.register("estimate_torque_with_dynamics")
@dataclass
class TorqueEstimatorProcessorStep(ObservationProcessorStep):
    """Estimate joint torques using rigid-body dynamics.

    Selects between ``lpf`` and ``ekf`` backends via ``estimation_method``. The
    backend steps synchronously on the control loop — one estimator step per new
    measurement. The state-smoother EKF gets its smoothness from the filter, not
    from oversampling, so no background thread is needed.

    Published obs keys (per motor ``{m}``):
      {m}.filtered/vel_rad      — filtered joint velocity (rad/s)
      {m}.filtered/current      — filtered current (signed, low-passed)
      {m}.model/tau_gravity     — gravity torque (N·m)
      {m}.model/tau_friction    — friction torque (N·m)
      {m}.model/tau_coriolis    — Coriolis term (N·m)
      {m}.model/tau_inertial    — inertial term (N·m)
      {m}.model/tau_motor       — signed motor torque (N·m)
      {m}.model/tau_model       — sum of model terms (N·m)
      {m}.estimated/tau_ext     — external torque estimate (N·m)
    """

    # ── Required ──────────────────────────────────────────────────────────────
    motor_names: list[str] = field(default_factory=list)

    # ── URDF / model ──────────────────────────────────────────────────────────
    urdf_path: str = ""
    robot_type: str = "so101_follower"
    base_dir: Optional[str] = None
    calibration_path: Optional[str] = None
    robot_id: Optional[str] = None
    friction_model: Optional[str] = None

    # ── Backend selection ─────────────────────────────────────────────────────
    estimation_method: str = "ekf"   # "lpf" | "ekf"
    sample_hz: float = 30.0          # control-loop rate; sizes the LPF moving-average windows
    emit_model_terms: bool = True
    # Compile M/G/C to native .so via casadi.external (ekf/symbolic only; ~4.8× faster).
    use_codegen: bool = False

    # ── LPF cutoff frequencies (lpf backend only) ────────────────────────────
    signal_cutoff_hz: float = 15.0          # velocity + current LPF
    acceleration_cutoff_hz: float = 10.0    # FD acceleration smoother
    current_filter_cutoff_hz: float = 15.0  # current filter

    # ── EKF noise params (disturbance observer: x=[q, dq, tau_motor, tau_ext]) ──
    ekf_Q_dq: float = 0.051
    ekf_Q_tau_motor: float = 5.0e-3        # tau_motor random-walk process noise
    ekf_Q_tau_ext: float = 1.0e-2          # tau_ext (disturbance) random-walk process noise (tuned)
    ekf_R_q: float = 5.9e-7                # position measurement noise (rad²)
    ekf_R_dq: float = 0.013               # velocity measurement noise ((rad/s)²)
    ekf_R_tau_motor: float = 0.05          # tau_motor (current) measurement noise (N·m)² (tuned)
    ekf_use_velocity_measurement: bool = True

    # ── Static friction gate ──────────────────────────────────────────────────
    # None = auto: gate OFF when the active friction calibration has an
    # identifiable κ (load-dependent), ON otherwise (see E030 gate study).
    use_static_gate: Optional[bool] = None

    # ── Zero-load τ_ext tare ──────────────────────────────────────────────────
    # Subtract the per-joint empty-gripper τ_ext offset measured by
    # scripts/hpi_tare_zero_load.py ({robot_id}_tau_ext_tare.json in the
    # calibration dir). Removes the constant gravity/friction model residual.
    apply_tau_ext_tare: bool = True

    # ── Internal state ────────────────────────────────────────────────────────
    _dynamics_model: Optional[SOArmDynamicsModel] = field(default=None, init=False, repr=False)
    _backend: Any = field(default=None, init=False, repr=False)
    _tau_ext_tare: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        try:
            self._initialize()
        except Exception as e:
            logger.error("Failed to initialize torque estimator: %s", e)
            self._initialized = False

    def _initialize(self):
        if self._initialized:
            return

        # ── Resolve URDF ──────────────────────────────────────────────────────
        if self.urdf_path:
            urdf_path = Path(self.urdf_path)
            base_dir = Path(self.base_dir) if self.base_dir else Path(__file__).parent.parent
            if not urdf_path.is_absolute():
                urdf_path = base_dir / urdf_path
        else:
            urdf_path = get_default_urdf_path(self.robot_type)
            base_dir = urdf_path.parent

        logger.info("Loading URDF: %s", urdf_path)
        if not urdf_path.exists():
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        # EKF needs symbolic dynamics for the Jacobians used by the backend.
        use_symbolic = self.estimation_method == "ekf"

        self._dynamics_model = SOArmDynamicsModel(
            urdf_path=urdf_path,
            robot_type=self.robot_type,
            use_symbolic=use_symbolic,
            base_dir=base_dir,
        )

        # CasADi fallback: the compiler downgrades itself to numerical when CasADi is not
        # installed, but the EKF cannot run without the symbolic Jacobians — fall back to
        # the LPF backend (numerical differentiation) instead of dying.
        if self.estimation_method == "ekf" and self._dynamics_model.compiler.ca is None:
            logger.warning(
                "estimation_method='ekf' requires CasADi, which is not installed — "
                "falling back to the LPF estimator (numerical differentiation). "
                "Install `casadi` (and pinocchio with CasADi support) to use the EKF."
            )
            self.estimation_method = "lpf"
            self._dynamics_model.use_symbolic = False

        # Optional native code-generation for the dynamics terms (symbolic path only).
        if self.use_codegen and use_symbolic:
            if self._dynamics_model.compile_and_load_codegen():
                logger.info("✅ Code-generated dynamics loaded (faster M/G/C)")
            else:
                logger.warning("use_codegen requested but unavailable — using numerical/symbolic path")

        # Auto-load friction calibration
        if self.robot_id and not self.calibration_path:
            try:
                from .friction_calibration import build_dynamics_calibration_path, load_dynamics_calibration_payload
                payload = load_dynamics_calibration_payload(self.robot_id)
                if payload is not None:
                    self.calibration_path = str(build_dynamics_calibration_path(self.robot_id))
                    logger.info("Loaded friction calibration for robot.id=%s", self.robot_id)
                else:
                    logger.warning(
                        "No friction calibration for robot.id=%s — run lerobot-calibrate-so-dynamics",
                        self.robot_id,
                    )
            except Exception as _e:
                logger.warning("Could not auto-load friction calibration: %s", _e)

        self._dynamics_model.compiler.robot_id = self.robot_id
        self._dynamics_model.compiler.friction_model = (
            self.friction_model or self._dynamics_model.friction_model
        )
        setattr(
            self._dynamics_model.compiler,
            "dynamics_calibration_path",
            str(Path(self.calibration_path)) if self.calibration_path else None,
        )

        # ── Instantiate selected backend ──────────────────────────────────────
        if self.estimation_method not in ("ekf", "lpf"):
            raise ValueError(
                f"Unknown estimation_method={self.estimation_method!r}. "
                "Valid options: 'ekf', 'lpf'."
            )

        if self.estimation_method == "ekf":
            try:
                ekf_cfg = EKFConfig(
                    Q_dq=self.ekf_Q_dq,
                    Q_tau_motor=self.ekf_Q_tau_motor,
                    Q_tau_ext=self.ekf_Q_tau_ext,
                    R_q=self.ekf_R_q,
                    R_dq=self.ekf_R_dq,
                    R_tau_motor=self.ekf_R_tau_motor,
                    use_velocity_measurement=self.ekf_use_velocity_measurement,
                )
                self._backend = EKFEstimator(
                    dynamics_model=self._dynamics_model,
                    motor_names=self.motor_names,
                    robot_type=self.robot_type,
                    robot_id=self.robot_id,
                    friction_model=self.friction_model,
                    ekf_config=ekf_cfg,
                    use_static_gate=self.use_static_gate,
                )
                logger.info("✅ EKF backend initialized")
            except (ImportError, RuntimeError) as e:
                logger.warning("EKF backend init failed (%s) — falling back to LPF", e)
                self.estimation_method = "lpf"

        if self.estimation_method == "lpf":
            self._backend = LPFEstimator(
                dynamics_model=self._dynamics_model,
                motor_names=self.motor_names,
                robot_type=self.robot_type,
                robot_id=self.robot_id,
                friction_model=self.friction_model,
                sample_hz=self.sample_hz,
                velocity_filter_cutoff_hz=self.signal_cutoff_hz,
                acceleration_filter_cutoff_hz=self.acceleration_cutoff_hz,
                current_filter_cutoff_hz=self.current_filter_cutoff_hz,
                use_static_gate=self.use_static_gate,
            )
            logger.info("✅ LPF backend initialized")

        # ── Zero-load τ_ext tare (optional, per robot_id) ─────────────────────
        if self.apply_tau_ext_tare and self.robot_id:
            try:
                from .friction_calibration import load_tau_ext_tare
                offsets = load_tau_ext_tare(self.robot_id, self.motor_names)
                if offsets is not None:
                    self._tau_ext_tare = np.array(
                        [offsets[m] for m in self.motor_names], dtype=float
                    )
                    logger.info(
                        "Loaded zero-load τ_ext tare for robot.id=%s: %s",
                        self.robot_id,
                        {m: round(offsets[m], 4) for m in self.motor_names},
                    )
                else:
                    logger.info(
                        "No τ_ext tare for robot.id=%s — run scripts/hpi_tare_zero_load.py "
                        "with an empty-gripper recording to remove the constant offset",
                        self.robot_id,
                    )
            except Exception as _e:
                logger.warning("Could not load τ_ext tare: %s", _e)

        logger.info("✅ TorqueEstimatorProcessorStep initialized (%s, %d motors)",
                    self.estimation_method, len(self.motor_names))
        self._initialized = True

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        if not self._initialized:
            return features
        obs_features = features.get(PipelineFeatureType.OBSERVATION, {})
        for motor in self.motor_names:
            obs_features[f"{motor}.filtered/vel_rad"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
            obs_features[f"{motor}.filtered/current"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
            obs_features[f"{motor}.estimated/tau_ext"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
            if self.emit_model_terms:
                for term in ("tau_motor", "tau_gravity", "tau_friction",
                             "tau_coriolis", "tau_inertial", "tau_model"):
                    obs_features[f"{motor}.model/{term}"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        return features

    def reset(self) -> None:
        """Restart the estimator from its initial state (filters, EKF covariance, gate memory).

        Call when the observation stream had a gap, e.g. before a weighing run that follows a
        policy-controlled phase during which this pipeline was not fed.
        """
        if self._backend is not None and hasattr(self._backend, "reset"):
            self._backend.reset()

    def observation(self, obs: RobotObservation) -> RobotObservation:
        if not self._initialized or self._backend is None:
            return obs

        try:
            now_s = time.perf_counter()

            # Positions (deg → rad)
            q = np.deg2rad(np.array([float(obs[f"{motor}.pos"]) for motor in self.motor_names]))

            # Hardware velocity (deg/s → rad/s)
            dq_hw = np.deg2rad(np.array([
                float(obs.get(f"{motor}.vel_hw", obs.get(f"{motor}.vel", 0.0)))
                for motor in self.motor_names
            ]))

            # Unsigned raw current — backends apply sign internally from load_raw/dq.
            # Do NOT pass current_raw_signed here: if sign=0 (both load_raw=0 and vel=0),
            # current_raw_signed is zero even when current_raw > 0, which causes
            # tau_motor_meas=0 and tau_ext absorbs the gravity torque.
            i_motor_raw = np.array([
                float(obs.get(f"{motor}.current_raw", 0.0))
                for motor in self.motor_names
            ])

            load_raw = np.array([
                float(obs.get(f"{motor}.load_raw", 0.0)) for motor in self.motor_names
            ])

            # Step the estimator synchronously on this measurement.
            result = self._backend.step(q, dq_hw, i_motor_raw, load_raw, t=now_s)

            # Zero-load tare: subtract the empty-gripper τ_ext residual (constant
            # per-joint offset). Downstream consumers (TCP wrench, HPI) read the
            # published keys, so the correction propagates automatically.
            tau_ext = np.asarray(result.tau_ext, dtype=float)
            if self._tau_ext_tare is not None:
                tau_ext = tau_ext - self._tau_ext_tare

            # ── Publish signals ───────────────────────────────────────────────
            for i, motor in enumerate(self.motor_names):
                # filtered
                obs[f"{motor}.filtered/vel_rad"] = float(result.vel_rad[i])
                obs[f"{motor}.filtered/current"] = float(result.current_filtered[i])

                # estimated
                obs[f"{motor}.estimated/tau_ext"] = float(tau_ext[i])

                if self.emit_model_terms:
                    obs[f"{motor}.model/tau_motor"]    = float(result.tau_motor[i])
                    obs[f"{motor}.model/tau_gravity"]  = float(result.tau_gravity[i])
                    obs[f"{motor}.model/tau_friction"] = float(result.tau_friction[i])
                    obs[f"{motor}.model/tau_coriolis"] = float(result.tau_coriolis[i])
                    obs[f"{motor}.model/tau_inertial"] = float(result.tau_inertial[i])
                    obs[f"{motor}.model/tau_model"]    = float(result.tau_model[i])

        except Exception:
            logger.exception("Error in torque estimation")

        return obs
