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
Symbolic dynamics compiler using Pinocchio + CasADi.

This module compiles robot dynamics equations to symbolic CasADi
expressions when the Pinocchio CasADi bindings are available. The
resulting graphs are fully symbolic in ``q`` and ``dq``.

Key functions:
    - M(q): Inertia matrix
    - G(q): Gravity vector
    - C(q, dq)·dq: Coriolis/centrifugal term vector
    - B(dq): Friction torque term driven by calibration parameters
"""

import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from .friction_calibration import DEFAULT_FRICTION_MODEL, normalize_friction_model_name

logger = logging.getLogger(__name__)


class SymbolicDynamicsCompiler:
    """Compile robot dynamics to symbolic casADi functions."""

    def __init__(self, pinocchio_model, pinocchio_data, use_symbolic: bool = False):
        """
        Initialize symbolic dynamics compiler.

        Args:
            pinocchio_model: Pinocchio robot model
            pinocchio_data: Pinocchio robot data object
            use_symbolic: If True, create symbolic (casADi) functions for code generation.
                         If False, use numerical functions for direct computation.

        Raises:
            ImportError: If required packages not available
        """
        self.model = pinocchio_model
        self.data = pinocchio_data
        self.use_symbolic = use_symbolic
        self.nq = self.model.nq
        self.nv = self.model.nv

        # Try importing casadi if symbolic compilation requested
        self.ca = None
        self.cpin = None
        self.cmodel = None
        self.cdata = None
        if use_symbolic:
            try:
                import casadi
                import pinocchio.casadi as cpin

                self.ca = casadi
                self.cpin = cpin
                self.cmodel = cpin.Model(self.model)
                self.cdata = self.cmodel.createData()
                logger.info("casADi imported for symbolic compilation")
            except ImportError as e:
                logger.warning(f"casADi not available; falling back to numerical: {e}")
                self.use_symbolic = False

        # Cache compiled functions
        self._M_fn = None
        self._G_fn = None
        self._C_fn = None
        self._M_casadi_fn = None
        self._G_casadi_fn = None
        self._C_casadi_fn = None
        self._B_casadi_fn = None
        self._M_expr = None
        self._G_expr = None
        self._C_expr = None
        self._B_expr = None

        self.robot_type = None
        self.robot_id = None
        self.friction_model = DEFAULT_FRICTION_MODEL
        self.friction_viscous_B = np.zeros(self.nv)
        self.friction_coulomb_Fc = np.zeros(self.nv)
        self.friction_epsilon = np.full(self.nv, 0.05)
        self.friction_stribeck_Fs = np.zeros(self.nv)
        self.friction_stribeck_vs = np.full(self.nv, 0.1)
        self.friction_kappa = np.zeros(self.nv)
        self.friction_delta = np.full(self.nv, 2.0)

        logger.info(
            f"SymbolicDynamicsCompiler initialized (nq={self.nq}, nv={self.nv}, symbolic={self.use_symbolic})"
        )

    def set_friction_parameters(
        self,
        viscous_B: np.ndarray,
        coulomb_Fc: np.ndarray,
        epsilon: np.ndarray,
        stribeck_Fs: np.ndarray | None = None,
        stribeck_vs: np.ndarray | None = None,
        kappa: np.ndarray | None = None,
        delta: np.ndarray | None = None,
        friction_model: str | None = None,
        robot_id: str | None = None,
    ) -> None:
        """Set calibrated friction parameters used by B(dq)."""
        self.friction_viscous_B = np.asarray(viscous_B, dtype=float).reshape(-1)
        self.friction_coulomb_Fc = np.asarray(coulomb_Fc, dtype=float).reshape(-1)
        self.friction_epsilon = np.asarray(epsilon, dtype=float).reshape(-1)
        self.friction_stribeck_Fs = np.asarray(
            stribeck_Fs if stribeck_Fs is not None else coulomb_Fc,
            dtype=float,
        ).reshape(-1)
        self.friction_stribeck_vs = np.asarray(
            stribeck_vs if stribeck_vs is not None else np.full_like(self.friction_viscous_B, 0.1),
            dtype=float,
        ).reshape(-1)
        self.friction_kappa = np.asarray(
            kappa if kappa is not None else np.zeros_like(self.friction_viscous_B),
            dtype=float,
        ).reshape(-1)
        self.friction_delta = np.asarray(
            delta if delta is not None else np.full_like(self.friction_viscous_B, 2.0),
            dtype=float,
        ).reshape(-1)
        self.friction_model = normalize_friction_model_name(friction_model)
        self.robot_id = robot_id
        self._B_fn = None
        self._B_casadi_fn = None
        self._B_expr = None

    def compute_M(self, q: np.ndarray) -> np.ndarray:
        """
        Compute inertia matrix M(q).

        Args:
            q: Joint positions (nq,)

        Returns:
            Inertia matrix (nq, nq), positive definite
        """
        try:
            import pinocchio as pin
        except ImportError as e:
            raise ImportError("pinocchio required") from e

        # Update robot configuration
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)

        # Compute inertia matrix via CRBA (Composite Rigid Body Algorithm)
        M = pin.crba(self.model, self.data, q)

        return np.array(M)

    def compute_G(self, q: np.ndarray) -> np.ndarray:
        """
        Compute gravity vector G(q).

        Args:
            q: Joint positions (nq,)

        Returns:
            Gravity vector (nq,)
        """
        try:
            import pinocchio as pin
        except ImportError as e:
            raise ImportError("pinocchio required") from e

        # Compute generalized gravity (torques needed to counteract gravity)
        G = pin.computeGeneralizedGravity(self.model, self.data, q)

        return np.array(G)

    def compute_C(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """
        Compute the Coriolis/centrifugal term C(q, dq)·dq via Pinocchio RNEA.

        Using the recursive Newton–Euler algorithm with zero acceleration:
            rnea(q, dq, 0) = C(q, dq)·dq + G(q)
            rnea(q,  0, 0) = G(q)
        so C(q, dq)·dq = rnea(q, dq, 0) − rnea(q, 0, 0). This is the exact
        velocity-quadratic term (from ∂M/∂q Christoffel symbols) and matches the
        symbolic CasADi path (``_compile_C_symbolic``) bit-for-bit.

        NOTE: the previous implementation numerically differentiated GRAVITY and
        returned (∂G/∂q)·dq, which is the gravity gradient — NOT the Coriolis term.
        That produced large spurious torques on the gravity-loaded joints
        (shoulder_lift / elbow_flex), corrupting every numerical-path consumer
        (offline dataset recompute, friction calibration fitting, LPF fallback).

        Args:
            q: Joint positions (nq,)
            dq: Joint velocities (nv,)

        Returns:
            Coriolis/centrifugal term C(q, dq)·dq as a column vector (nq, 1)
        """
        try:
            import pinocchio as pin
        except ImportError as e:
            raise ImportError("pinocchio required") from e

        zero_v = np.zeros(self.nv)
        zero_a = np.zeros(self.nv)
        tau_full = pin.rnea(self.model, self.data, q, np.asarray(dq, dtype=float), zero_a)
        g_q = pin.rnea(self.model, self.data, q, zero_v, zero_a)
        return (tau_full - g_q).reshape(-1, 1)

    def get_M_function(self) -> Callable:
        """
        Get compiled inertia function M(q).

        Returns:
            Function: q (nq,) → M(q) (nq, nq)
        """
        if self._M_fn is not None:
            return self._M_fn

        if self.use_symbolic and self.ca is not None:
            self._M_fn = self._compile_M_symbolic()
        else:
            self._M_fn = self.compute_M

        return self._M_fn

    def get_G_function(self) -> Callable:
        """
        Get compiled gravity function G(q).

        Returns:
            Function: q (nq,) → G(q) (nq,)
        """
        if self._G_fn is not None:
            return self._G_fn

        if self.use_symbolic and self.ca is not None:
            self._G_fn = self._compile_G_symbolic()
        else:
            self._G_fn = self.compute_G

        return self._G_fn

    def get_C_function(self) -> Callable:
        """
        Get compiled Coriolis function C(q, dq).

        Returns:
            Function: (q (nq,), dq (nv,)) → C_dq (nq,)
        """
        if self._C_fn is not None:
            return self._C_fn

        if self.use_symbolic and self.ca is not None:
            self._C_fn = self._compile_C_symbolic()
        else:
            self._C_fn = self.compute_C

        return self._C_fn

    def compute_B(self, dq: np.ndarray) -> np.ndarray:
        """Compute calibrated friction torque B(dq)."""
        dq = np.asarray(dq, dtype=float).reshape(-1)
        if dq.size != self.nv:
            raise ValueError(f"Expected dq to have {self.nv} elements, got {dq.size}")

        eps = np.maximum(self.friction_epsilon, 1e-6)
        tanh_term = np.tanh(dq / eps)

        if normalize_friction_model_name(self.friction_model) == DEFAULT_FRICTION_MODEL:
            stribeck_scale = self.friction_coulomb_Fc + (
                self.friction_stribeck_Fs - self.friction_coulomb_Fc
            ) * np.exp(-((np.abs(dq) / np.maximum(self.friction_stribeck_vs, 1e-6)) ** self.friction_delta))
            return self.friction_viscous_B * dq + stribeck_scale * tanh_term

        return self.friction_viscous_B * dq + self.friction_coulomb_Fc * tanh_term

    def compute_B_static(self, balance_demand: np.ndarray) -> np.ndarray:
        """Static-friction regime: smooth saturation of the balance demand.

        When the joint is at rest static friction can supply any torque up to
        τ_s_break = τ_Coulomb + τ_Stribeck_peak.  We approximate this with a
        tanh saturator — the same mathematical primitive used in the kinetic
        model — so the result is C-infinity and CasADi-differentiable:

            τ_f_static = τ_s_break · tanh(ρ / τ_s_break)

        Behaviour:
          |ρ| ≪ τ_s_break  →  τ_f ≈ ρ          (friction perfectly balances load)
          |ρ| ≫ τ_s_break  →  τ_f → ±τ_s_break  (saturates at breakaway)

        Args:
            balance_demand: ρ = τ_motor − G(q) − C(q,dq̇)dq̇ − M(q)d²q
                            The net torque friction must supply at standstill.
        Returns:
            τ_f_static  (nv,)
        """
        balance_demand = np.asarray(balance_demand, dtype=float).reshape(-1)
        tau_s_break = np.maximum(
            self.friction_coulomb_Fc + self.friction_stribeck_Fs, 1e-6
        )
        return tau_s_break * np.tanh(balance_demand / tau_s_break)

    def compute_B_with_static(
        self,
        dq: np.ndarray,
        N: np.ndarray,
        balance_demand: np.ndarray,
    ) -> np.ndarray:
        """Friction with smooth static-to-kinetic transition (Module B + A).

        Blends two physically correct regimes using a per-joint mixing weight
        α(|dq̇|) = tanh(|dq̇| / ω_trans)²  (C-infinity, 0 at rest → 1 at speed):

          α = 0  (rest):    τ_f = τ_static(ρ)      — absorbs load up to breakaway
          α = 1  (moving):  τ_f = τ_kinetic(dq̇, N) — calibrated Stribeck model

        The transition width ω_trans = 2·ε keeps the blend consistent with the
        existing tanh(dq̇/ε) parameterisation and avoids any discontinuity.

        Args:
            dq: Joint velocities (rad/s), shape (nv,).
            N:  Load proxy for Stribeck load-dependent term, shape (nv,).
            balance_demand: ρ = τ_motor − G − C·dq̇ − M·d²q, shape (nv,).

        Returns:
            τ_f (nv,)  — blended friction torque, correct at both rest and speed.
        """
        dq            = np.asarray(dq,            dtype=float).reshape(-1)
        balance_demand = np.asarray(balance_demand, dtype=float).reshape(-1)

        # Transition velocity: 2× the tanh smoothing ε, clamped to ≤ 0.1 rad/s.
        # The 0.1 rad/s cap prevents joints with saturated ε (e.g. gripper ε≈1.0)
        # from staying in the static regime at observable velocities.
        # At 0.1 rad/s the STS3215 velocity register reports at least 1–2 counts,
        # so the cap ensures the transition completes before the noise floor.
        omega_trans = np.minimum(
            np.maximum(self.friction_epsilon, 1e-6) * 2.0,
            0.1,
        )

        # α ∈ [0,1]: squared tanh is everywhere C-infinity and avoids the
        # EKF Jacobian singularity that a hard sigmoid causes near zero.
        alpha = np.tanh(np.abs(dq) / omega_trans) ** 2

        tau_static  = self.compute_B_static(balance_demand)
        tau_kinetic = self.compute_B_load_dep(dq, N)

        return (1.0 - alpha) * tau_static + alpha * tau_kinetic

    def compute_B_load_dep(self, dq: np.ndarray, N: np.ndarray) -> np.ndarray:
        """Compute load-dependent Stribeck friction torque B(dq, N) — Model C.

        Extends compute_B by adding κ·|N|·tanh(dq/ε) and a configurable Stribeck
        shape exponent δ (previously hardcoded to 2).  When κ=0 and δ=2 this is
        identical to the standard Stribeck model.
        """
        dq = np.asarray(dq, dtype=float).reshape(-1)
        N = np.asarray(N, dtype=float).reshape(-1)
        if dq.size != self.nv:
            raise ValueError(f"Expected dq to have {self.nv} elements, got {dq.size}")
        if N.size != self.nv:
            raise ValueError(f"Expected N to have {self.nv} elements, got {N.size}")

        eps = np.maximum(self.friction_epsilon, 1e-6)
        tanh_term = np.tanh(dq / eps)
        stribeck_scale = self.friction_coulomb_Fc + (
            self.friction_stribeck_Fs - self.friction_coulomb_Fc
        ) * np.exp(-((np.abs(dq) / np.maximum(self.friction_stribeck_vs, 1e-6)) ** self.friction_delta))
        return (
            self.friction_viscous_B * dq
            + stribeck_scale * tanh_term
            + self.friction_kappa * np.abs(N) * tanh_term
        )

    def get_B_function(self) -> Callable:
        """Get calibrated friction function B(dq)."""
        if getattr(self, "_B_fn", None) is not None:
            return self._B_fn

        if self.use_symbolic and self.ca is not None:
            self._B_fn = self._compile_B_symbolic()
        else:
            self._B_fn = self.compute_B

        return self._B_fn

    def _compile_M_symbolic(self) -> Callable:
        """Compile M(q) to symbolic CasADi expression."""
        if self.ca is None or self.cpin is None or self.cmodel is None or self.cdata is None:
            raise RuntimeError("casADi symbolic backend not available")

        logger.info("Compiling M(q) to symbolic CasADi function...")

        q_sym = self.ca.SX.sym("q", self.nq, 1)
        M_sym = self.cpin.crba(self.cmodel, self.cdata, q_sym)
        self._M_expr = M_sym
        
        # Create CasADi Function that can be called with numpy arrays
        self._M_casadi_fn = self.ca.Function("M", [q_sym], [M_sym])

        def M_func(q_val):
            # Convert to numpy if needed, call CasADi function, return as numpy
            q_val = np.asarray(q_val, dtype=float).flatten()
            M_result = self._M_casadi_fn(q_val)
            return np.asarray(M_result, dtype=float)

        return M_func

    def _compile_G_symbolic(self) -> Callable:
        """Compile G(q) to symbolic CasADi expression."""
        if self.ca is None or self.cpin is None or self.cmodel is None or self.cdata is None:
            raise RuntimeError("casADi symbolic backend not available")

        logger.info("Compiling G(q) to symbolic CasADi function...")

        q_sym = self.ca.SX.sym("q", self.nq, 1)
        zero_v = self.ca.SX.zeros(self.nv, 1)
        zero_a = self.ca.SX.zeros(self.nv, 1)
        G_sym = self.cpin.rnea(self.cmodel, self.cdata, q_sym, zero_v, zero_a)
        self._G_expr = G_sym
        
        # Create CasADi Function that can be called with numpy arrays
        self._G_casadi_fn = self.ca.Function("G", [q_sym], [G_sym])

        def G_func(q_val):
            # Convert to numpy if needed, call CasADi function, return as numpy
            q_val = np.asarray(q_val, dtype=float).flatten()
            G_result = self._G_casadi_fn(q_val)
            return np.asarray(G_result, dtype=float)

        return G_func

    def _compile_C_symbolic(self) -> Callable:
        """Compile C(q, dq)·dq to symbolic CasADi expression."""
        if self.ca is None or self.cpin is None or self.cmodel is None or self.cdata is None:
            raise RuntimeError("casADi symbolic backend not available")

        logger.info("Compiling C(q, dq)·dq to symbolic CasADi function...")

        q_sym = self.ca.SX.sym("q", self.nq, 1)
        dq_sym = self.ca.SX.sym("dq", self.nv, 1)
        zero_a = self.ca.SX.zeros(self.nv, 1)
        
        # Get symbolic gravity
        G_sym = self.cpin.rnea(self.cmodel, self.cdata, q_sym, self.ca.SX.zeros(self.nv, 1), zero_a)
        
        # Compute full inverse dynamics with velocity
        tau_full = self.cpin.rnea(self.cmodel, self.cdata, q_sym, dq_sym, zero_a)
        
        # C(q, dq)·dq = tau_full - G(q)
        C_dq_sym = tau_full - G_sym
        self._C_expr = C_dq_sym
        
        # Create CasADi Function that can be called with numpy arrays
        self._C_casadi_fn = self.ca.Function("C_dq", [q_sym, dq_sym], [C_dq_sym])

        def C_func(q_val, dq_val):
            # Convert to numpy if needed, call CasADi function, return as numpy
            q_val = np.asarray(q_val, dtype=float).flatten()
            dq_val = np.asarray(dq_val, dtype=float).flatten()
            C_result = self._C_casadi_fn(q_val, dq_val)
            return np.asarray(C_result, dtype=float)

        return C_func

    def _compile_B_symbolic(self) -> Callable:
        """Compile B(dq, N) to a symbolic CasADi function.

        The compiled function accepts both dq and N (load proxy) as inputs so
        the CasADi expression graph is correct for all model families:
          - Standard Stribeck (Model B):  B(dq, N) = viscous·dq + scale·tanh + 0·|N|
          - Load-dependent (Model A/C):   B(dq, N) = viscous·dq + scale·tanh + κ·|N|·tanh

        Callers that do not have N can pass a zero vector; κ will be zero for
        non-load-dependent models anyway (set by set_friction_parameters).
        The Stribeck shape exponent δ is taken from self.friction_delta (calibrated).
        """
        if self.ca is None or self.cpin is None or self.cmodel is None or self.cdata is None:
            raise RuntimeError("casADi symbolic backend not available")

        logger.info("Compiling B(dq, N) to symbolic CasADi function...")

        dq_sym = self.ca.SX.sym("dq", self.nv, 1)
        N_sym = self.ca.SX.sym("N", self.nv, 1)

        eps = self.ca.DM(np.maximum(self.friction_epsilon, 1e-6)).reshape((self.nv, 1))
        viscous = self.ca.DM(self.friction_viscous_B).reshape((self.nv, 1))
        coulomb = self.ca.DM(self.friction_coulomb_Fc).reshape((self.nv, 1))
        stribeck_fs = self.ca.DM(self.friction_stribeck_Fs).reshape((self.nv, 1))
        stribeck_vs = self.ca.DM(np.maximum(self.friction_stribeck_vs, 1e-6)).reshape((self.nv, 1))
        delta = self.ca.DM(np.maximum(self.friction_delta, 0.5)).reshape((self.nv, 1))
        kappa = self.ca.DM(self.friction_kappa).reshape((self.nv, 1))

        tanh_term = self.ca.tanh(dq_sym / eps)
        if normalize_friction_model_name(self.friction_model) == DEFAULT_FRICTION_MODEL:
            stribeck_scale = coulomb + (stribeck_fs - coulomb) * self.ca.exp(
                -((self.ca.fabs(dq_sym) / stribeck_vs) ** delta)
            )
            B_sym = viscous * dq_sym + stribeck_scale * tanh_term + kappa * self.ca.fabs(N_sym) * tanh_term
        else:
            B_sym = viscous * dq_sym + coulomb * tanh_term

        self._B_expr = B_sym
        _B_casadi_fn = self.ca.Function("B", [dq_sym, N_sym], [B_sym])
        self._B_casadi_fn = _B_casadi_fn

        def B_func(dq_val, N_val=None):
            dq_val = np.asarray(dq_val, dtype=float).flatten()
            if N_val is None:
                N_val = np.zeros_like(dq_val)
            N_val = np.asarray(N_val, dtype=float).flatten()
            result = _B_casadi_fn(dq_val, N_val)
            return np.asarray(result, dtype=float)

        return B_func

    def compile_friction_jacobian(self) -> object:
        """Compile ∂τ_f/∂dq via CasADi automatic differentiation.

        Returns a CasADi Function: (dq: nv, N: nv) → diagonal of ∂τ_f/∂dq (nv,).

        The diagonal is sufficient because friction is joint-local (no cross-coupling).
        This function is used by DisturbanceEKF to linearise the process model.

        Raises:
            RuntimeError: If CasADi is not available (use_symbolic must be True).
        """
        if self.ca is None:
            raise RuntimeError(
                "CasADi symbolic backend is required for the EKF friction Jacobian. "
                "Set use_symbolic=True when constructing SOArmDynamicsModel."
            )

        logger.info("Compiling ∂τ_f/∂dq friction Jacobian via CasADi autodiff...")

        dq_sym = self.ca.SX.sym("dq", self.nv, 1)
        N_sym = self.ca.SX.sym("N", self.nv, 1)

        eps = self.ca.DM(np.maximum(self.friction_epsilon, 1e-6)).reshape((self.nv, 1))
        viscous = self.ca.DM(self.friction_viscous_B).reshape((self.nv, 1))
        coulomb = self.ca.DM(self.friction_coulomb_Fc).reshape((self.nv, 1))
        stribeck_fs = self.ca.DM(self.friction_stribeck_Fs).reshape((self.nv, 1))
        stribeck_vs = self.ca.DM(np.maximum(self.friction_stribeck_vs, 1e-6)).reshape((self.nv, 1))
        delta = self.ca.DM(np.maximum(self.friction_delta, 0.5)).reshape((self.nv, 1))
        kappa = self.ca.DM(self.friction_kappa).reshape((self.nv, 1))

        tanh_term = self.ca.tanh(dq_sym / eps)
        if normalize_friction_model_name(self.friction_model) == DEFAULT_FRICTION_MODEL:
            stribeck_scale = coulomb + (stribeck_fs - coulomb) * self.ca.exp(
                -((self.ca.fabs(dq_sym) / stribeck_vs) ** delta)
            )
            B_sym = viscous * dq_sym + stribeck_scale * tanh_term + kappa * self.ca.fabs(N_sym) * tanh_term
        else:
            B_sym = viscous * dq_sym + coulomb * tanh_term

        # Full Jacobian via CasADi autodiff; extract diagonal (friction is diagonal).
        J_full = self.ca.jacobian(B_sym, dq_sym)                          # (nv, nv)
        J_diag = self.ca.vertcat(*[J_full[i, i] for i in range(self.nv)]) # (nv, 1)

        return self.ca.Function("dtau_f_ddq", [dq_sym, N_sym], [J_diag])

    def compile_gravity_jacobian(self) -> object:
        """Compile ∂g/∂q (diagonal) via CasADi autodiff.

        Returns a CasADi Function: (q: nq,) → diagonal of ∂g/∂q (nq,).

        Used by DisturbanceEKF to linearise the process model F[1,0] term,
        which captures how gravity torque changes as the joint rotates.

        Raises:
            RuntimeError: If CasADi/Pinocchio-casadi is not available.
        """
        if self.ca is None or self.cpin is None or self.cmodel is None or self.cdata is None:
            raise RuntimeError(
                "CasADi symbolic backend is required for the EKF gravity Jacobian. "
                "Set use_symbolic=True when constructing SOArmDynamicsModel."
            )

        logger.info("Compiling ∂g/∂q gravity Jacobian via CasADi autodiff...")

        q_sym = self.ca.SX.sym("q", self.nq, 1)
        zero_v = self.ca.SX.zeros(self.nv, 1)
        zero_a = self.ca.SX.zeros(self.nv, 1)
        G_sym = self.cpin.rnea(self.cmodel, self.cdata, q_sym, zero_v, zero_a)

        J_full = self.ca.jacobian(G_sym, q_sym)                              # (nq, nq)
        J_diag = self.ca.vertcat(*[J_full[i, i] for i in range(self.nq)])   # (nq, 1)

        return self.ca.Function("dG_dq", [q_sym], [J_diag])

    def compile_coriolis_jacobian(self) -> object:
        """Compile ∂(C·dq)/∂dq (diagonal) via CasADi autodiff.

        Returns a CasADi Function: (q: nq, dq: nv) → diagonal of ∂(C·dq)/∂dq (nq,).

        Used by DisturbanceEKF to linearise the process model F[1,1] term,
        which captures how the Coriolis-velocity product changes with velocity.

        Raises:
            RuntimeError: If CasADi/Pinocchio-casadi is not available.
        """
        if self.ca is None or self.cpin is None or self.cmodel is None or self.cdata is None:
            raise RuntimeError(
                "CasADi symbolic backend is required for the EKF Coriolis Jacobian. "
                "Set use_symbolic=True when constructing SOArmDynamicsModel."
            )

        logger.info("Compiling ∂(C·dq)/∂dq Coriolis Jacobian via CasADi autodiff...")

        q_sym = self.ca.SX.sym("q", self.nq, 1)
        dq_sym = self.ca.SX.sym("dq", self.nv, 1)
        zero_v = self.ca.SX.zeros(self.nv, 1)
        zero_a = self.ca.SX.zeros(self.nv, 1)

        G_sym = self.cpin.rnea(self.cmodel, self.cdata, q_sym, zero_v, zero_a)
        tau_full = self.cpin.rnea(self.cmodel, self.cdata, q_sym, dq_sym, zero_a)
        C_dq_sym = tau_full - G_sym

        J_full = self.ca.jacobian(C_dq_sym, dq_sym)                          # (nq, nv)
        J_diag = self.ca.vertcat(*[J_full[i, i] for i in range(self.nq)])    # (nq, 1)

        return self.ca.Function("d_Cdq_ddq", [q_sym, dq_sym], [J_diag])

    def get_raw_casadi_functions(self) -> dict[str, object]:
        """Return the raw CasADi Function objects for export and code generation."""
        if not self.use_symbolic or self.ca is None:
            raise RuntimeError("Symbolic compilation is disabled; raw CasADi functions are unavailable.")

        if self._M_casadi_fn is None:
            self.get_M_function()
        if self._G_casadi_fn is None:
            self.get_G_function()
        if self._C_casadi_fn is None:
            self.get_C_function()

        return {
            "M": self._M_casadi_fn,
            "G": self._G_casadi_fn,
            "C_dq": self._C_casadi_fn,
        }

    def get_symbolic_expressions(self) -> dict[str, object]:
        """Return the raw symbolic expressions used to build the exported functions."""
        if not self.use_symbolic or self.ca is None:
            raise RuntimeError("Symbolic compilation is disabled; raw expressions are unavailable.")

        if self._M_expr is None:
            self.get_M_function()
        if self._G_expr is None:
            self.get_G_function()
        if self._C_expr is None:
            self.get_C_function()
        if self._B_expr is None:
            self.get_B_function()

        return {"M": self._M_expr, "G": self._G_expr, "C_dq": self._C_expr, "B": self._B_expr}

    def print_info(self) -> None:
        """Print compiler configuration."""
        print("\n" + "=" * 60)
        print("Symbolic Dynamics Compiler")
        print("=" * 60)
        print(f"Configuration DOF (nq): {self.nq}")
        print(f"Velocity DOF (nv):      {self.nv}")
        print(f"Symbolic compilation:   {self.use_symbolic}")
        print(f"casADi available:       {self.ca is not None}")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    # Example usage (requires URDF)
    try:
        from urdf_loader import URDFLoader

        loader = URDFLoader(Path(__file__).parent.parent / "SOARM101" / "SO101" / "so101_new_calib.urdf")
        model, data = loader.load()

        compiler = SymbolicDynamicsCompiler(model, data, use_symbolic=False)
        compiler.print_info()

        # Test computation
        q_test = np.zeros(model.nq)
        dq_test = np.zeros(model.nv)

        print("Testing dynamics computation...")
        M = compiler.compute_M(q_test)
        print(f"✅ M(q) shape: {M.shape}, min eigenvalue: {np.linalg.eigvalsh(M)[0]:.6f}")

        G = compiler.compute_G(q_test)
        print(f"✅ G(q) shape: {G.shape}, magnitude: {np.linalg.norm(G):.6f}")

        C_dq = compiler.compute_C(q_test, dq_test)
        print(f"✅ C(q, dq)*dq shape: {C_dq.shape}, magnitude: {np.linalg.norm(C_dq):.6f}")

    except Exception as e:
        logger.error(f"Error: {e}")
