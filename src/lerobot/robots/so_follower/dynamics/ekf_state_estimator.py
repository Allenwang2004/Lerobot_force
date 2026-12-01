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

"""EKF full-state estimator.

This is the symbolic EKF backend. It requires a SOArmDynamicsModel built with
``use_symbolic=True`` so the dynamics compiler can provide exact Jacobians.

The estimator keeps a 4-state per-joint disturbance observer:
    x_i = [q_i, dq_i, tau_motor,i, tau_ext,i]

q, dq and tau_motor are tracked through the rigid-body dynamics (linearised with the
symbolic Jacobians); tau_motor is measured from the motor current; tau_ext is an
*unmeasured* disturbance state inferred from the velocity dynamics. The equation of
motion carries the external torque explicitly:

    M·ddq = tau_motor − coupling − friction − tau_ext

so under a static external load — high motor current but no acceleration — the filter
satisfies BOTH the current measurement and the (near-zero) velocity measurement by
attributing the imbalance to tau_ext, instead of attenuating its tau_motor estimate.
This is what lets the EKF recover real external loads (see scripts/hpi_ekf_tune.py and
the known-load weight validation). tau_ext is reported directly from the state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from .dynamics_matrices import SOArmDynamicsModel
from .dynamics_types import TorqueEstimate
from .friction_calibration import MODEL_A_NAME, friction_model_uses_load_dependency, normalize_friction_model_name
from .motor_parameters import STS3215_CURRENT_RAW_TO_mA, infer_motor_torque_sign
from .signal_filters import EMAFilter
from .static_equilibrium import StaticEquilibriumGate

# Cutoff (Hz) for the EMA filter on the kinematic acceleration used by the inertial term.
_INERTIAL_ACCEL_CUTOFF_HZ: float = 10.0

# Velocity floor (rad/s) for evaluating the friction Jacobian ∂τ_f/∂dq. The kinetic-friction
# smoothing tanh(dq/ε) — and the load-dependent κ·|N|·tanh term in particular — has a derivative
# ∝ 1/ε that spikes to O(10²–10³) within |dq|<ε. Through a low-inertia joint that spike makes the
# linearised F matrix huge and blows up the covariance (NaN). The standstill regime is governed by
# the static gate, not this kinetic derivative, so we evaluate the Jacobian at a floored |dq|.
_FRICTION_JAC_DQ_FLOOR: float = 0.05
# Absolute safety clamp on the per-joint friction Jacobian so no calibration can destabilise the EKF.
_FRICTION_JAC_MAX: float = 50.0

logger = logging.getLogger(__name__)


_POS_RES_RAD: float = (360.0 / 4095.0) * (np.pi / 180.0)
_VEL_RES_RAD_S: float = 0.732 * 2.0 * np.pi / 60.0
_VEL_NOISE_SIGMA_UNITS: float = 1.5
_SIGMA_TAU_JOINT_Nm: float = 0.0713 * 5.0
_M_HEAVY_kg_m2: float = 0.05
_M_LIGHT_kg_m2: float = 0.005
_M_REP_kg_m2: float = np.sqrt(_M_HEAVY_kg_m2 * _M_LIGHT_kg_m2)
_DT_REF: float = 1.0 / 100.0
_Q_DQ_DEFAULT: float = (_SIGMA_TAU_JOINT_Nm / _M_REP_kg_m2 * _DT_REF) ** 2


@dataclass
class EKFConfig:
    """Per-joint EKF noise parameters.

    Design: a DISTURBANCE-OBSERVER EKF with state x = [q, dq, tau_motor, tau_ext]. q, dq and
    tau_motor are tracked through the rigid-body dynamics (linearised with the symbolic
    Jacobians); tau_motor is measured from the motor current; tau_ext is an unmeasured
    random-walk state. The acceleration model is M·ddq = tau_motor − coupling − friction − tau_ext,
    so the external torque absorbs the static-load imbalance and tau_motor is NOT attenuated.

    Tuning:
      • Q_tau_ext   → bandwidth/smoothness of the external-torque estimate.
            lower  = smoother, slower tau_ext (rejects noise AND fast contacts)
            higher = more responsive to contact, noisier in free space
      • R_tau_motor → how tightly the motor-torque state follows the (noisy) current.
      • Q_tau_motor → random-walk rate of the motor-torque state.
    R_q / R_dq come from the STS3215 quantisation spec (validated via scripts/hpi_ekf_tune.py).
    """

    R_q: float = (0.5 * _POS_RES_RAD) ** 2
    R_dq: float = (_VEL_NOISE_SIGMA_UNITS * _VEL_RES_RAD_S) ** 2
    R_tau_motor: float = 0.05  # motor-torque (current-derived) measurement noise (N·m)²
    use_velocity_measurement: bool = True

    Q_q: float = 1.0e-8
    Q_dq: float = _Q_DQ_DEFAULT
    Q_tau_motor: float = 5.0e-3  # random-walk process noise on the motor-torque state
    Q_tau_ext: float = 1.0e-2    # random-walk process noise on the external-torque state (tuned:
    #                              matches LPF free-space smoothness, beats it on load fidelity)

    P0_q: float = (2.0 * _POS_RES_RAD) ** 2
    P0_dq: float = (2.0 * _VEL_RES_RAD_S) ** 2
    P0_tau_motor: float = 1.0
    P0_tau_ext: float = 1.0


def _resolve_static_gate(use_static_gate: bool | None, dynamics_model: Any, tag: str) -> bool:
    """Resolve the static-gate setting; None = auto from the active calibration.

    The calibration study (docs/project/EXPERIMENT_JOURNAL_ARCH.md E030) showed the static
    gate's standstill absorption scales with load through the κ·N term: it helps
    κ=0 calibrations (URDF defaults / free-space-only) but injects a
    load-dependent bias with an identifiable κ. Auto: gate OFF when the active
    friction model is load-dependent with any non-negligible κ; ON otherwise.
    """
    if use_static_gate is not None:
        return bool(use_static_gate)
    kappa = getattr(dynamics_model.compiler, "friction_kappa", None)
    load_dep = friction_model_uses_load_dependency(dynamics_model.friction_model)
    has_kappa = kappa is not None and bool(np.any(np.abs(np.asarray(kappa, dtype=float)) > 1e-3))
    resolved = not (load_dep and has_kappa)
    logger.info(
        "%s static gate auto-resolved to %s (load_dep=%s, identifiable κ=%s)",
        tag, resolved, load_dep, has_kappa,
    )
    return resolved


class JointEKF:
    """4-state disturbance-observer EKF for a single joint: x = [q, dq, tau_motor, tau_ext]."""

    def __init__(self, config: EKFConfig) -> None:
        self.cfg = config
        self.x: np.ndarray = np.zeros(4)
        self.P: np.ndarray = np.diag(
            [config.P0_q, config.P0_dq, config.P0_tau_motor, config.P0_tau_ext]
        )
        self._initialized = False
        # Innovation-consistency diagnostics (filled by update(); used for offline tuning).
        self.last_innovation: np.ndarray | None = None
        self.last_S: np.ndarray | None = None
        self.last_nis: float | None = None

    def initialize(self, q: float, dq: float, tau_m: float) -> None:
        # tau_ext initialised to 0 (no external load assumed at start).
        self.x = np.array([float(q), float(dq), float(tau_m), 0.0], dtype=float)
        self.P = np.diag(
            [self.cfg.P0_q, self.cfg.P0_dq, self.cfg.P0_tau_motor, self.cfg.P0_tau_ext]
        )
        self._initialized = True

    def reset(self) -> None:
        self._initialized = False
        self.x = np.zeros(4)
        self.P = np.diag(
            [self.cfg.P0_q, self.cfg.P0_dq, self.cfg.P0_tau_motor, self.cfg.P0_tau_ext]
        )
        self.last_innovation = None
        self.last_S = None
        self.last_nis = None

    def predict(
        self,
        dt: float,
        coupling_i: float,
        friction_i: float,
        M_ii: float,
        dtau_f_ddq_i: float,
        dG_dq_i: float = 0.0,
        dCdq_ddq_i: float = 0.0,
    ) -> None:
        q, dq, tau_m, tau_e = self.x
        Mii = max(float(M_ii), 1e-9)
        # Forward dynamics with the external torque carried explicitly:
        #   ddq = (τ_motor − G − C·dq − friction − τ_ext) / M
        ddq = (tau_m - float(coupling_i) - float(friction_i) - tau_e) / Mii

        self.x = np.array([
            q + dq * dt + 0.5 * ddq * dt * dt,
            dq + ddq * dt,
            tau_m,
            tau_e,
        ])

        # ∂ddq/∂q ≈ −(dG/dq)/M, ∂ddq/∂dq = −(dτ_f/ddq + d(C·dq)/ddq)/M,
        # ∂ddq/∂τ_m = 1/M, ∂ddq/∂τ_e = −1/M.
        ddq_dq_ = -float(dG_dq_i) / Mii
        ddq_ddq = -(float(dtau_f_ddq_i) + float(dCdq_ddq_i)) / Mii
        ddq_dtm = 1.0 / Mii
        ddq_dte = -1.0 / Mii
        F = np.array([
            [1.0 + 0.5 * dt * dt * ddq_dq_, dt + 0.5 * dt * dt * ddq_ddq,
             0.5 * dt * dt * ddq_dtm, 0.5 * dt * dt * ddq_dte],
            [dt * ddq_dq_, 1.0 + dt * ddq_ddq, dt * ddq_dtm, dt * ddq_dte],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)

        Q = np.diag([self.cfg.Q_q, self.cfg.Q_dq, self.cfg.Q_tau_motor, self.cfg.Q_tau_ext])
        self.P = F @ self.P @ F.T + Q

    def update(self, q_meas: float, dq_hw: float | None, tau_m_meas: float) -> None:
        # Measurements: q, [dq], tau_motor. tau_ext is NOT measured — it is inferred.
        h_rows = [[1.0, 0.0, 0.0, 0.0]]
        z_list = [float(q_meas)]
        r_list = [self.cfg.R_q]
        if dq_hw is not None and self.cfg.use_velocity_measurement:
            h_rows.append([0.0, 1.0, 0.0, 0.0])
            z_list.append(float(dq_hw))
            r_list.append(self.cfg.R_dq)
        n_kin = len(z_list)  # kinematic measurements (q[,dq]) — used for the NIS diagnostic
        # The motor torque (from current) is a measurement of the tau_motor state.
        h_rows.append([0.0, 0.0, 1.0, 0.0])
        z_list.append(float(tau_m_meas))
        r_list.append(self.cfg.R_tau_motor)

        H = np.array(h_rows)
        z = np.array(z_list)
        R = np.diag(r_list)

        inn = z - H @ self.x
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T)
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ inn
        # Joseph form keeps P symmetric positive-definite under repeated updates.
        IKH = np.eye(4) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        # Normalised Innovation Squared on the KINEMATIC measurements only (target dim=n_kin),
        # so adding the force-balance pseudo-measurement doesn't shift the consistency target.
        inn_k = inn[:n_kin]
        S_k = S[:n_kin, :n_kin]
        self.last_innovation = inn
        self.last_S = S
        try:
            self.last_nis = float(inn_k @ np.linalg.solve(S_k, inn_k))
        except np.linalg.LinAlgError:
            self.last_nis = float("nan")


class DisturbanceEKF:
    """n-joint disturbance EKF backed by symbolic Jacobians."""

    def __init__(self, n_joints: int, compiler: Any, config: EKFConfig | None = None) -> None:
        self.n = n_joints
        self.cfg = config or EKFConfig()
        self._dtau_f_fn = compiler.compile_friction_jacobian()
        self._dG_dq_fn = compiler.compile_gravity_jacobian()
        self._dCdq_dq_fn = compiler.compile_coriolis_jacobian()
        self.filters: list[JointEKF] = [JointEKF(self.cfg) for _ in range(n_joints)]
        self._prev_t: float | None = None

    @property
    def q_est(self) -> np.ndarray:
        return np.array([f.x[0] for f in self.filters])

    @property
    def dq_est(self) -> np.ndarray:
        return np.array([f.x[1] for f in self.filters])

    @property
    def tau_motor_est(self) -> np.ndarray:
        return np.array([f.x[2] for f in self.filters])

    @property
    def tau_ext_est(self) -> np.ndarray:
        return np.array([f.x[3] for f in self.filters])

    @property
    def P_tau_diag(self) -> np.ndarray:
        """Variance of the external-torque (disturbance) state — the reported quantity."""
        return np.array([f.P[3, 3] for f in self.filters])

    @property
    def nis(self) -> np.ndarray:
        """Per-joint last Normalised Innovation Squared (NaN before first update)."""
        return np.array(
            [f.last_nis if f.last_nis is not None else np.nan for f in self.filters], dtype=float
        )

    @property
    def nis_dim(self) -> int:
        """Measurement dimension dim(z); the target time-average of NIS for consistency."""
        return 2 if self.cfg.use_velocity_measurement else 1

    @property
    def initialized(self) -> bool:
        return self._prev_t is not None

    def reset(self) -> None:
        for f in self.filters:
            f.reset()
        self._prev_t = None

    def step(
        self,
        t: float,
        q_meas: np.ndarray,
        dq_hw: np.ndarray,
        tau_motor_meas: np.ndarray,
        M_mat: np.ndarray,
        coupling: np.ndarray,
        tau_f: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._prev_t is None:
            for i, f in enumerate(self.filters):
                f.initialize(float(q_meas[i]), float(dq_hw[i]), float(tau_motor_meas[i]))
            self._prev_t = float(t)
            return (
                dq_hw.copy(),
                np.asarray(tau_motor_meas, dtype=float).copy(),
                np.zeros(self.n),
                np.full(self.n, self.cfg.P0_tau_ext),
            )

        dt = max(float(t) - float(self._prev_t), 1e-6)
        self._prev_t = float(t)

        q_for_jac = self.q_est
        dq_for_jac = self.dq_est
        # Evaluate the friction Jacobian at a floored |dq| (the ∝1/ε spike inside |dq|<ε is a
        # smoothing artifact governed by the static gate, not a real linearisation), then clamp.
        dq_for_friction_jac = np.maximum(np.abs(dq_for_jac), _FRICTION_JAC_DQ_FLOOR)
        dtau_f_ddq = np.asarray(self._dtau_f_fn(dq_for_friction_jac, coupling), dtype=float).flatten()
        dtau_f_ddq = np.clip(dtau_f_ddq, -_FRICTION_JAC_MAX, _FRICTION_JAC_MAX)
        dG_dq = np.asarray(self._dG_dq_fn(q_for_jac), dtype=float).flatten()
        dCdq_ddq = np.asarray(self._dCdq_dq_fn(q_for_jac, dq_for_jac), dtype=float).flatten()

        for i, f in enumerate(self.filters):
            if not f._initialized:
                f.initialize(float(q_meas[i]), float(dq_hw[i]), float(tau_motor_meas[i]))
                continue

            f.predict(
                dt=dt,
                coupling_i=float(coupling[i]),
                friction_i=float(tau_f[i]),
                M_ii=max(float(M_mat[i, i]), 1e-9),
                dtau_f_ddq_i=float(dtau_f_ddq[i]),
                dG_dq_i=float(dG_dq[i]),
                dCdq_ddq_i=float(dCdq_ddq[i]),
            )
            f.update(float(q_meas[i]), float(dq_hw[i]), float(tau_motor_meas[i]))

        return self.dq_est, self.tau_motor_est, self.tau_ext_est, self.P_tau_diag


class EKFEstimator:
    """Full EKF state estimator. Requires CasADi via a symbolic dynamics model."""

    def __init__(
        self,
        dynamics_model: SOArmDynamicsModel,
        motor_names: list[str],
        robot_type: str = "so101_follower",
        robot_id: str | None = None,
        friction_model: str | None = None,
        ekf_config: EKFConfig | None = None,
        use_static_gate: bool | None = None,
    ) -> None:
        if not dynamics_model.use_symbolic:
            raise ImportError(
                "EKFEstimator requires a SOArmDynamicsModel built with use_symbolic=True."
            )

        self.dynamics_model = dynamics_model
        self.motor_names = motor_names
        self.robot_type = robot_type
        self.robot_id = robot_id
        self.friction_model = friction_model
        self._use_static_gate_arg = use_static_gate

        n = len(motor_names)
        if n != dynamics_model.model.nq:
            raise ValueError(f"motor_names length ({n}) != model DOF ({dynamics_model.model.nq})")

        dynamics_model.set_friction_parameters(
            motor_names=motor_names,
            robot_id=robot_id,
            friction_model=friction_model,
        )
        self._has_calibration = bool(robot_id or friction_model)
        self.use_static_gate = _resolve_static_gate(
            self._use_static_gate_arg, dynamics_model, "EKF"
        )

        self._ekf = DisturbanceEKF(n_joints=n, compiler=dynamics_model.compiler, config=ekf_config)
        self._n = n

        # ── Static equilibrium gate (Module B) ───────────────────────────────
        if self._has_calibration:
            tau_s_break = (
                dynamics_model.compiler.friction_coulomb_Fc
                + dynamics_model.compiler.friction_stribeck_Fs
            )
        else:
            import numpy as _np
            from .motor_parameters import SO101_FOLLOWER_FRICTION_DEFAULTS as _D
            tau_s_break = _np.full(n, _D["coulomb_Fc"] * 2.0)
        self._static_gate = StaticEquilibriumGate(n=n, tau_s_break=tau_s_break)

        # Kinematic acceleration for the inertial term: EMA-filtered derivative of the EKF
        # velocity estimate, used in the τ_ext residual G + C·dq + friction + M·ddq.
        self._prev_dq_est: np.ndarray | None = None
        self._prev_t_inertial: float | None = None
        self._acc_filter = EMAFilter(n_signals=n, cutoff_hz=_INERTIAL_ACCEL_CUTOFF_HZ)

        logger.info("✅ EKFEstimator initialized for %d motors (%s)", self._n, robot_type)

    def reset(self) -> None:
        self._ekf.reset()
        self._static_gate.reset()
        self._prev_dq_est = None
        self._prev_t_inertial = None
        self._acc_filter.reset()

    @property
    def last_nis(self) -> np.ndarray:
        """Per-joint NIS from the most recent update (for offline tuning/consistency)."""
        return self._ekf.nis

    @property
    def nis_dim(self) -> int:
        """Measurement dimension dim(z); target time-average of NIS for a consistent filter."""
        return self._ekf.nis_dim

    def step(
        self,
        q: np.ndarray,
        dq_hw: np.ndarray,
        i_motor_raw: np.ndarray,
        load_raw: np.ndarray | None,
        t: float,
    ) -> TorqueEstimate:
        q = np.asarray(q, dtype=float)
        dq_hw = np.asarray(dq_hw, dtype=float)
        i_motor_raw = np.asarray(i_motor_raw, dtype=float)

        dq_for_sign = self._ekf.dq_est if self._ekf.initialized else dq_hw
        sign = infer_motor_torque_sign(load_raw, dq_for_sign, len(self.motor_names))
        zero_mask = sign == 0
        if np.any(zero_mask):
            if q is not None:
                g_sign = np.sign(self.dynamics_model.gravity(np.asarray(q, dtype=float)))
                g_sign[g_sign == 0] = 1.0
                sign[zero_mask] = g_sign[zero_mask]
            else:
                sign[zero_mask] = 1.0

        current_filtered = np.asarray(i_motor_raw, dtype=float) * sign
        # Motor-torque MEASUREMENT (noisy, from current). The EKF filters it into a state.
        tau_motor_meas = self._convert_current(i_motor_raw, load_raw, dq_for_sign, q=q)

        # Prior force terms (at the previous estimate) drive the predict step.
        M_mat = self.dynamics_model.inertia(q)
        tau_gravity = self.dynamics_model.gravity(q)
        tau_coriolis_prior = self.dynamics_model.coriolis(q, dq_for_sign)
        coupling_prior = tau_gravity + tau_coriolis_prior
        # Friction term driving the predict step. Gated: static/kinetic blend where the
        # standstill regime absorbs the holding torque (τ_motor − coupling) up to τ_s_break,
        # so τ_ext stays near 0 at rest. Un-gated: kinetic friction only (≈0 at rest), so the
        # holding torque leaks into the τ_ext state.
        if self.use_static_gate:
            balance_demand_prior = tau_motor_meas - coupling_prior
            tau_friction_prior = self._friction_with_static(dq_for_sign, coupling_prior, balance_demand_prior)
        else:
            tau_friction_prior = self._friction(dq_for_sign, N=coupling_prior)

        dq_est, tau_motor_est, tau_ext_est, P_tau_diag = self._ekf.step(
            t=t,
            q_meas=q,
            dq_hw=dq_hw,
            tau_motor_meas=tau_motor_meas,
            M_mat=M_mat,
            coupling=coupling_prior,
            tau_f=tau_friction_prior,
        )

        # ── Output: τ_ext is the disturbance STATE (x[3]) ─────────────────────────────
        # The filter carries the external torque explicitly in its acceleration model
        # (M·ddq = τ_motor − coupling − friction − τ_ext), so a static external load is
        # attributed to τ_ext directly instead of attenuating τ_motor. The model terms below
        # are recomputed from the smoothed states for the published {motor}.model/* signals
        # and the friction static gate; they satisfy τ_motor ≈ τ_model + τ_ext by construction.
        tau_coriolis = self.dynamics_model.coriolis(q, dq_est)
        coupling = tau_gravity + tau_coriolis

        if self._prev_dq_est is not None and self._prev_t_inertial is not None:
            dt_acc = max(float(t) - self._prev_t_inertial, 1e-6)
            ddq_kin = (dq_est - self._prev_dq_est) / dt_acc
        else:
            ddq_kin = np.zeros(self._n)
        ddq_kin = self._acc_filter.step(ddq_kin, t=float(t))
        self._prev_dq_est = dq_est.copy()
        self._prev_t_inertial = float(t)
        tau_inertial = M_mat @ ddq_kin

        # Model friction term (published as {motor}.model/tau_friction). Gated: static/kinetic
        # blend with a balance demand that excludes the external torque (now an explicit state)
        # so the gate sees only the internal holding torque. Un-gated: kinetic friction only.
        if self.use_static_gate:
            balance_demand = tau_motor_est - coupling - tau_inertial - tau_ext_est
            tau_friction = self._friction_with_static(dq_est, coupling, balance_demand)
        else:
            tau_friction = self._friction(dq_est, N=coupling)

        tau_model = tau_gravity + tau_friction + tau_coriolis + tau_inertial
        tau_ext = tau_ext_est

        return TorqueEstimate(
            vel_rad=dq_est,
            current_filtered=current_filtered,
            tau_ext=tau_ext,
            tau_var=P_tau_diag,
            tau_motor=tau_motor_est,
            tau_gravity=tau_gravity,
            tau_friction=tau_friction,
            tau_coriolis=tau_coriolis,
            tau_inertial=tau_inertial,
            tau_model=tau_model,
        )

    def _convert_current(
        self,
        i_motor_raw: np.ndarray,
        load_raw: np.ndarray | None,
        dq: np.ndarray,
        q: np.ndarray | None = None,
    ) -> np.ndarray:
        i_A = np.abs(i_motor_raw) * STS3215_CURRENT_RAW_TO_mA / 1000.0
        tau_magnitude = self.dynamics_model.compute_torque_from_current(i_A, self.motor_names)
        sign = infer_motor_torque_sign(load_raw, dq, len(self.motor_names))
        zero_mask = sign == 0
        if np.any(zero_mask):
            if q is not None:
                g_sign = np.sign(self.dynamics_model.gravity(np.asarray(q, dtype=float)))
                g_sign[g_sign == 0] = 1.0
                sign[zero_mask] = g_sign[zero_mask]
            else:
                sign[zero_mask] = 1.0
        return tau_magnitude * sign

    def _friction(self, dq: np.ndarray, N: np.ndarray | None = None) -> np.ndarray:
        if not self._has_calibration:
            return np.zeros(len(self.motor_names), dtype=float)
        if N is not None and friction_model_uses_load_dependency(self.friction_model):
            return self.dynamics_model.friction_torque(dq, np.asarray(N, dtype=float).reshape(-1))
        return self.dynamics_model.friction_torque(dq)

    def _friction_with_static(
        self, dq: np.ndarray, N: np.ndarray, balance_demand: np.ndarray
    ) -> np.ndarray:
        """Friction with smooth static-to-kinetic transition (Module B + A)."""
        if not self._has_calibration:
            return np.zeros(len(self.motor_names), dtype=float)
        return self.dynamics_model.friction_torque_with_static(dq, N, balance_demand)