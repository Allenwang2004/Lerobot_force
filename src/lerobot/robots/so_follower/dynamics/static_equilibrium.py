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

"""Static equilibrium gate — Module B from the disturbance-estimation spec.

Problem (without this gate)
----------------------------
The friction model τ_f(dq) uses tanh(dq/ε) as a sign proxy, which gives
τ_f(0) = 0.  At standstill the model therefore reports zero friction even
though physical static friction can supply any torque up to the breakaway
limit τ_s_break = τ_Coulomb + τ_Stribeck.  The uncompensated residual
ρ = τ_motor − G − C·dq − M·ddq is then entirely attributed to τ_ext,
producing phantom contact forces at rest.

Solution
---------
A per-joint *soft deadband* (smooth soft-threshold):

    τ_ext_i = ρ_i · max(0, 1 − τ_s_break_i / √(ρ_i² + μ²))

when joint i is classified as *static*.  This shrinks any residual whose
magnitude falls below the breakaway torque to zero, while passing the excess
cleanly.  The sqrt-based smooth absolute value keeps the operator
analytically differentiable (no kink at ρ=0).

Static/moving classification uses a Schmitt trigger (hysteresis) to prevent
chattering near zero velocity:
    • Enter *moving*: |dq_i| > ω_min_high   OR  |ddq_i| > α_min
    • Enter *static*: |dq_i| < ω_min_low   AND |ddq_i| < α_min

Default thresholds are tuned above the STS3215 velocity-register noise floor
(~0.077 rad/s per quantisation step); ω_min_high = 0.05 rad/s sits above
that noise floor.

References
----------
Spec document §2 (Module B) by Eduardo Cappiello, 2026.
"""

from __future__ import annotations

import numpy as np


class StaticEquilibriumGate:
    """Smooth per-joint static-friction deadband gate.

    Parameters
    ----------
    n : int
        Number of joints.
    tau_s_break : np.ndarray, shape (n,)
        Per-joint breakaway torque (N·m) = τ_Coulomb + τ_Stribeck_peak.
        Obtained from the friction calibration JSON.
    omega_min_high : float
        Velocity threshold for *entering* the moving state (rad/s).
    omega_min_low : float
        Velocity threshold for *returning* to the static state (rad/s).
    alpha_min : float
        Acceleration threshold; if |ddq| > alpha_min the joint is moving
        regardless of velocity (rad/s²).
    mu : float
        Smoothing constant for the sqrt-based soft absolute value.
        Smaller = sharper gate (but less smooth at ρ=0).
    """

    def __init__(
        self,
        n: int,
        tau_s_break: np.ndarray,
        omega_min_high: float = 0.05,
        omega_min_low: float = 0.01,
        alpha_min: float = 0.10,
        mu: float = 1e-3,
    ) -> None:
        self.n = n
        self.tau_s_break = np.asarray(tau_s_break, dtype=float).reshape(n)
        self.omega_min_high = float(omega_min_high)
        self.omega_min_low = float(omega_min_low)
        self.alpha_min = float(alpha_min)
        self.mu = float(mu)
        # Start assuming all joints are static (conservative; filter warms up quickly)
        self._static = np.ones(n, dtype=bool)

    def reset(self) -> None:
        """Reset to all-static assumption (call at episode boundaries)."""
        self._static[:] = True

    @property
    def static_mask(self) -> np.ndarray:
        """Boolean array: True = joint currently classified as static."""
        return self._static.copy()

    def apply(
        self,
        tau_ext: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        """Apply the smooth static-friction gate.

        Parameters
        ----------
        tau_ext : np.ndarray, shape (n,)
            Raw disturbance-observer residual ρ = τ_motor − τ_model.
        dq : np.ndarray, shape (n,)
            LPF-filtered joint velocity (rad/s).
        ddq : np.ndarray, shape (n,)
            FD-estimated joint acceleration (rad/s²), may be noisy.

        Returns
        -------
        np.ndarray, shape (n,)
            Gated external torque estimate; phantom static residuals suppressed.
        """
        dq  = np.asarray(dq,  dtype=float)
        ddq = np.asarray(ddq, dtype=float)
        rho = np.asarray(tau_ext, dtype=float)

        # ── Schmitt trigger — update per-joint static flag ────────────────────
        abs_dq  = np.abs(dq)
        abs_ddq = np.abs(ddq)

        enter_moving = (abs_dq > self.omega_min_high) | (abs_ddq > self.alpha_min)
        enter_static = (abs_dq < self.omega_min_low)  & (abs_ddq < self.alpha_min)

        # Hysteresis: once moving, need to fall below ω_min_low to re-enter static.
        self._static = np.where(enter_moving, False,
                       np.where(enter_static, True, self._static))

        # ── Smooth soft-deadband — applied only to static joints ──────────────
        # Smooth |ρ|: √(ρ² + μ²)  — differentiable, avoids kink at ρ = 0.
        rho_abs_smooth = np.sqrt(rho ** 2 + self.mu ** 2)

        # Scale factor: max(0, 1 - τ_s_break / |ρ|_smooth).
        # - When |ρ| << τ_s_break: scale ≈ 0  → τ_ext ≈ 0 (absorbed by static friction)
        # - When |ρ| >> τ_s_break: scale ≈ 1 - τ_s_break/|ρ| → τ_ext ≈ ρ - τ_s_break·sign(ρ)
        scale = np.maximum(0.0, 1.0 - self.tau_s_break / rho_abs_smooth)

        # Apply gate only where the joint is classified as static.
        tau_gated = np.where(self._static, rho * scale, rho)

        return tau_gated
