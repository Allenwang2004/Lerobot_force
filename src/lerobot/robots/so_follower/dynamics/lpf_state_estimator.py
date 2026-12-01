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

"""LPF external-torque estimator.

Estimates external joint torques using a complementary velocity filter + EMA
low-pass filter. The raw signed current is filtered internally before torque
conversion. Does not use the EKF; CasADi is not required.

Pipeline:
    raw motor obs → complementary velocity filter → EMA LPF on signed current
    → dynamics terms (M, G, C, B) → τ_ext = τ_motor − G − C·dq − B

Output signal categories:
  filtered: vel_rad (complementary + EMA filtered velocity)
    model:    tau_gravity, tau_friction, tau_coriolis, tau_inertial,
                        tau_motor, tau_model
  estimated: tau_ext, tau_var (zeros — no variance for LPF)
"""

import logging

import numpy as np

from .dynamics_matrices import SOArmDynamicsModel
from .dynamics_types import TorqueEstimate
from .friction_calibration import MODEL_A_NAME, friction_model_uses_load_dependency, normalize_friction_model_name
from .motor_parameters import (
    STS3215_CURRENT_RAW_TO_mA,
    STS3215_TORQUE_CONSTANT_mNm_PER_A,
    infer_motor_torque_sign,
)
from .signal_filters import SignalFilter, complementary_filter_update
from .static_equilibrium import StaticEquilibriumGate

logger = logging.getLogger(__name__)

# Module-level defaults. Change before constructing LPFEstimator to adjust the
# entire pipeline without touching any call sites.
LPF_CUTOFF_HZ: float = 15.0        # velocity + current crossover (Hz)
LPF_ACCEL_CUTOFF_HZ: float = 10.0   # FD acceleration smoother (Hz)
LPF_CURRENT_CUTOFF_HZ: float = 15.0  # current filter cutoff (Hz)

class LPFEstimator:
    """LPF external-torque estimator using complementary filter + EMA.

    Requires no CasADi dependency. Use when simplicity is preferred over
    EKF accuracy, or as a fallback when CasADi is unavailable.

    Args:
        dynamics_model: SOArmDynamicsModel instance (Pinocchio, no CasADi required).
        motor_names: Joint names in order.
        robot_type: Robot type string for friction lookup.
        robot_id: Optional robot ID for per-robot calibration.
        friction_model: Friction model name override.
        sample_hz: Control-loop rate (for backlash predictor timing).
        velocity_filter_cutoff_hz: Cutoff frequency for complementary + EMA filter (Hz).
        acceleration_filter_cutoff_hz: Cutoff for the FD acceleration filter (Hz).
    """

    def __init__(
        self,
        dynamics_model: SOArmDynamicsModel,
        motor_names: list[str],
        robot_type: str = "so101_follower",
        robot_id: str | None = None,
        friction_model: str | None = None,
        sample_hz: float = 100.0,
        velocity_filter_cutoff_hz: float = LPF_CUTOFF_HZ,
        current_filter_cutoff_hz: float = LPF_CURRENT_CUTOFF_HZ,
        acceleration_filter_cutoff_hz: float = LPF_ACCEL_CUTOFF_HZ,
        use_static_gate: bool | None = None,
    ) -> None:
        self.dynamics_model = dynamics_model
        self.motor_names = motor_names
        self.robot_type = robot_type
        self.robot_id = robot_id
        self.friction_model = friction_model
        self.sample_hz = float(sample_hz)
        self._vel_cutoff_hz = velocity_filter_cutoff_hz
        self._cur_cutoff_hz = velocity_filter_cutoff_hz if current_filter_cutoff_hz is None else current_filter_cutoff_hz
        n = len(motor_names)

        if n != dynamics_model.model.nq:
            raise ValueError(
                f"motor_names length ({n}) != model DOF ({dynamics_model.model.nq})"
            )

        dynamics_model.set_friction_parameters(
            motor_names=motor_names,
            robot_id=robot_id,
            friction_model=friction_model,
        )
        self._has_calibration = bool(robot_id or friction_model)
        # None = auto: gate OFF when the active calibration has identifiable κ
        # (the standstill absorption scales with load via κ·N — see E030).
        from .ekf_state_estimator import _resolve_static_gate
        self.use_static_gate = _resolve_static_gate(use_static_gate, dynamics_model, "LPF")

        # ── Static equilibrium gate (Module B) ───────────────────────────────
        # Breakaway torque = Coulomb + Stribeck peak static friction per joint.
        # When calibrated, these come from the friction JSON; otherwise fall
        # back to conservative URDF defaults (2× Coulomb as rough estimate).
        if self._has_calibration:
            tau_s_break = (
                dynamics_model.compiler.friction_coulomb_Fc
                + dynamics_model.compiler.friction_stribeck_Fs
            )
        else:
            from .motor_parameters import SO101_FOLLOWER_FRICTION_DEFAULTS as _D
            tau_s_break = np.full(n, _D["coulomb_Fc"] * 2.0)
        self._static_gate = StaticEquilibriumGate(n=n, tau_s_break=tau_s_break)

        # Velocity and current filters — pass sample_hz so the filter can
        # compute window sizes (for moving-average) or alpha (for EMA).
        self._vel_lp_f = SignalFilter(
            n_signals=n, cutoff_hz=velocity_filter_cutoff_hz, sample_hz=self.sample_hz
        )
        self._cur_lp_f = SignalFilter(
            n_signals=n, cutoff_hz=self._cur_cutoff_hz, sample_hz=self.sample_hz
        )
        self._acc_lp_f = SignalFilter(
            n_signals=n, cutoff_hz=max(float(acceleration_filter_cutoff_hz), 1e-3), sample_hz=self.sample_hz
        )

        # Complementary filter state
        self._comp_state: np.ndarray | None = None
        self._prev_dq_hw: np.ndarray | None = None
        self._prev_q: np.ndarray | None = None
        self._prev_t: float | None = None
        self._prev_vel_lp: np.ndarray | None = None
        self._prev_vel_lp_time: float | None = None

    def reset(self) -> None:
        """Reset all internal filter state."""
        self._comp_state = None
        self._prev_dq_hw = None
        self._prev_q = None
        self._prev_t = None
        self._prev_vel_lp = None
        self._prev_vel_lp_time = None
        self._vel_lp_f.reset()
        self._cur_lp_f.reset()
        self._acc_lp_f.reset()
        self._static_gate.reset()

    def step(
        self,
        q: np.ndarray,
        dq_hw: np.ndarray,
        i_motor_raw: np.ndarray,
        load_raw: np.ndarray | None,
        t: float,
    ) -> TorqueEstimate:
        """Compute all torque terms for one time step.

        Args:
            q: Joint positions (rad). Shape (n,).
            dq_hw: Hardware velocity register (rad/s). Shape (n,).
            i_motor_raw: Unsigned raw motor currents. Shape (n,).
            load_raw: Raw load register (sign proxy). Shape (n,) or None.
            t: Timestamp (s).

        Returns:
            TorqueEstimate with new canonical field names.
        """
        n = len(self.motor_names)
        q = np.asarray(q, dtype=float)
        dq_hw = np.asarray(dq_hw, dtype=float)
        i_motor_raw = np.asarray(i_motor_raw, dtype=float)

        # ── Complementary + EMA velocity filter ──────────────────────────────
        if self._comp_state is None or self._prev_q is None or self._prev_t is None:
            self._comp_state = dq_hw.copy()
            self._prev_dq_hw = dq_hw.copy()
            self._prev_q = q.copy()
            self._prev_t = t
            comp_vel = dq_hw.copy()
        else:
            dt = max(t - self._prev_t, 1e-6)
            v_fd = (q - self._prev_q) / dt
            delta_hw = dq_hw - self._prev_dq_hw
            comp_vel = np.array([
                complementary_filter_update(
                    float(self._comp_state[j]),
                    float(delta_hw[j]),
                    float(v_fd[j]),
                    dt,
                    self._vel_cutoff_hz,
                )
                for j in range(n)
            ])
            self._comp_state = comp_vel.copy()
            self._prev_dq_hw = dq_hw.copy()
            self._prev_q = q.copy()
            self._prev_t = t

        # EMA low-pass on complementary velocity
        vel_filtered = self._vel_lp_f.step(comp_vel, t=t)

        # Finite-difference acceleration from EMA-smoothed velocity
        if self._prev_vel_lp is not None and self._prev_vel_lp_time is not None:
            dt_acc = max(t - self._prev_vel_lp_time, 1e-6)
            ddq_fd = (vel_filtered - self._prev_vel_lp) / dt_acc
        else:
            ddq_fd = np.zeros(n)
        ddq_fd = self._acc_lp_f.step(ddq_fd, t=t)
        self._prev_vel_lp = vel_filtered.copy()
        self._prev_vel_lp_time = t

        # ── Dynamics ──────────────────────────────────────────────────────────
        M_mat = self.dynamics_model.inertia(q)
        g_vec = self.dynamics_model.gravity(q)
        c_vec = self.dynamics_model.coriolis(q, vel_filtered)

        # Load proxy N = M·ddq + C·dq + g (used for load-dependent Stribeck term)
        tau_inertial_fd = M_mat @ ddq_fd
        N = tau_inertial_fd + c_vec + g_vec

        # Motor torque
        i_motor_signed = self._cur_lp_f.step(np.asarray(i_motor_raw, dtype=float), t=t)
        tau_motor = self._convert_current(i_motor_signed, load_raw, vel_filtered, q=q)

        tau_gravity  = g_vec
        tau_coriolis = c_vec
        tau_inertial = tau_inertial_fd

        # Balance demand ρ = τ_motor − G − C·dq − M·d²q  (torque friction must supply
        # to maintain equilibrium; excludes friction itself to avoid circular dependency).
        balance_demand = tau_motor - tau_gravity - tau_coriolis - tau_inertial

        # Friction: smooth static-to-kinetic blend (Module A + B).
        # Gated: at standstill absorbs balance_demand up to τ_s_break (no phantom τ_ext);
        # while moving, calibrated Stribeck sliding friction. Un-gated: kinetic friction
        # only (no standstill regime) — the holding torque then leaks into τ_ext at rest.
        if not self._has_calibration:
            tau_friction = np.zeros(len(self.motor_names), dtype=float)
        elif self.use_static_gate:
            tau_friction = self.dynamics_model.friction_torque_with_static(vel_filtered, N, balance_demand)
        else:
            tau_friction = self._friction(vel_filtered, N)

        tau_model = tau_gravity + tau_friction + tau_coriolis + tau_inertial
        tau_ext   = tau_motor - tau_model

        return TorqueEstimate(
            vel_rad=vel_filtered,
            current_filtered=i_motor_signed,
            tau_ext=tau_ext,
            tau_var=np.zeros(n),
            tau_motor=tau_motor,
            tau_gravity=tau_gravity,
            tau_friction=tau_friction,
            tau_coriolis=tau_coriolis,
            tau_inertial=tau_inertial,
            tau_model=tau_model,
        )

    # ── Backward-compat helpers (used by calibration.py and legacy tests) ────

    def convert_current_to_torque(
        self,
        i_motor_raw: np.ndarray,
        load_raw: np.ndarray | None = None,
        dq: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert raw motor currents to signed joint torques (N·m). Backward-compat API.

        When both load_raw and dq are None, sign defaults to +1 (positive convention).
        """
        i_A = np.asarray(i_motor_raw, dtype=float) * STS3215_CURRENT_RAW_TO_mA / 1000.0
        tau_magnitude = self.dynamics_model.compute_torque_from_current(i_A, self.motor_names)
        sign = infer_motor_torque_sign(load_raw, dq, len(self.motor_names))
        return tau_magnitude * sign

    def estimate_friction_torque(self, dq: np.ndarray, N: np.ndarray | None = None) -> np.ndarray:
        """Friction torque. Backward-compat API."""
        return self._friction(np.asarray(dq, dtype=float), N)

    def estimate_torque_with_gravity_only(
        self, q: np.ndarray, i_motor_raw: np.ndarray
    ) -> np.ndarray:
        """Motor torque - gravity torque. Backward-compat API, returns (n,) array."""
        q = np.asarray(q, dtype=float)
        motor = self.convert_current_to_torque(np.asarray(i_motor_raw, dtype=float))
        return motor - self.dynamics_model.gravity(q)

    def estimate_torque(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        i_motor_raw: np.ndarray,
        load_raw: np.ndarray | None = None,
        ddq_fd: np.ndarray | None = None,
        dq_hw: np.ndarray | None = None,
        t: float | None = None,
    ) -> TorqueEstimate:
        """Backward-compat wrapper around step(). Returns new TorqueEstimate."""
        import time as _time
        _t = t if t is not None else _time.perf_counter()
        _dq_hw = np.asarray(dq_hw, dtype=float) if dq_hw is not None else np.asarray(dq, dtype=float)
        return self.step(
            q=np.asarray(q, dtype=float),
            dq_hw=_dq_hw,
            i_motor_raw=np.asarray(i_motor_raw, dtype=float),
            load_raw=load_raw,
            t=_t,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _convert_current(
        self,
        i_motor_raw: np.ndarray,
        load_raw: np.ndarray | None,
        dq: np.ndarray,
        q: np.ndarray | None = None,
    ) -> np.ndarray:
        i_A = i_motor_raw * STS3215_CURRENT_RAW_TO_mA / 1000.0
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
