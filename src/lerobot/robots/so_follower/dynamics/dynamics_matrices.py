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
High-level dynamics model API for SO arm.

Provides easy-to-use interface for computing M(q), G(q), C(q,dq), B dynamics matrices.

Hardware frame and URDF frame (so101_new_calib.urdf) are identical — no sign conversion needed.
Motor observations (positions, velocities, currents) can be passed directly to Pinocchio.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from .friction_calibration import (
    DEFAULT_FRICTION_MODEL,
    friction_model_uses_load_dependency,
    get_friction_coulomb_Fc,
    get_friction_delta,
    get_friction_epsilon,
    get_friction_kappa,
    get_friction_stribeck_Fs,
    get_friction_stribeck_vs,
    get_friction_viscous_B,
    normalize_friction_model_name,
    resolve_active_friction_model,
)

from .motor_parameters import (
    SO100_FOLLOWER_GEAR_RATIOS,
    SO101_FOLLOWER_GEAR_RATIOS,
    SO101_LEADER_GEAR_RATIOS,
    STS3215_DEFAULT_GEARBOX_EFFICIENCY,
)
from .symbolic_dynamics import SymbolicDynamicsCompiler
from .urdf_loader import URDFLoader

logger = logging.getLogger(__name__)

_DYNAMICS_DIR = Path(__file__).parent.parent


def get_default_urdf_path(robot_type: str) -> Path:
    """Return the default URDF path for a given SO follower robot type."""
    if robot_type in ("so101_follower", "so_follower"):
        return _DYNAMICS_DIR / "SOARM101" / "SO101" / "so101_new_calib.urdf"
    elif robot_type == "so100_follower":
        return _DYNAMICS_DIR / "SOARM100" / "SO100" / "so100.urdf"
    else:
        raise ValueError(f"No default URDF known for robot_type: {robot_type}")


class SOArmDynamicsModel:
    """
    High-level SO arm dynamics model.

    Provides unified interface for computing dynamics matrices:
      - M(q): Inertia matrix
      - G(q): Gravity vector
      - C(q, dq): Coriolis/centrifugal effects
      - B(dq): Viscous damping
    """

    def __init__(
        self,
        urdf_path: str | Path,
        robot_type: str = "so101_follower",
        use_symbolic: bool = False,
        base_dir: Optional[str | Path] = None,
    ):
        """
        Initialize SO arm dynamics model.

        Args:
            urdf_path: Path to URDF file (relative to base_dir or absolute)
            robot_type: Robot model ("so101_follower", "so100_follower", or "so101_leader")
            use_symbolic: If True, compile to symbolic casADi functions
            base_dir: Base directory for resolving relative URDF paths

        Raises:
            FileNotFoundError: If URDF not found
            ImportError: If pinocchio not available
        """
        self.robot_type = robot_type
        self.use_symbolic = use_symbolic

        # Load URDF
        self.loader = URDFLoader(urdf_path, base_dir=base_dir)
        self.model, self.data = self.loader.load()

        # Create dynamics compiler
        self.compiler = SymbolicDynamicsCompiler(
            self.model, self.data, use_symbolic=use_symbolic
        )
        self.compiler.robot_type = robot_type
        self.compiler.urdf_path = str(self.loader.urdf_path)
        self.friction_model = DEFAULT_FRICTION_MODEL
        # Effective gearbox efficiency η applied in current→torque conversion. Defaults to
        # 1.0 (no change; keeps existing friction calibrations valid). Set from a known-load
        # fit via set_motor_efficiency() for the magnitude-corrected model.
        self.motor_efficiency = float(STS3215_DEFAULT_GEARBOX_EFFICIENCY)

        # Get gear ratios
        if robot_type in ("so101_follower", "so_follower"):
            self.gear_ratios = SO101_FOLLOWER_GEAR_RATIOS
        elif robot_type == "so100_follower":
            self.gear_ratios = SO100_FOLLOWER_GEAR_RATIOS
        elif robot_type == "so101_leader":
            self.gear_ratios = SO101_LEADER_GEAR_RATIOS
        else:
            raise ValueError(f"Unknown robot_type: {robot_type}")

        # Cached functions
        self._M_fn = None
        self._G_fn = None
        self._C_fn = None

    def set_friction_parameters(
        self,
        motor_names: list[str],
        robot_id: str | None = None,
        friction_model: str | None = None,
        calibration_dir: str | Path | None = None,
    ) -> None:
        """Load and attach calibrated friction parameters to the compiler."""
        self.friction_model = resolve_active_friction_model(
            robot_type=self.robot_type,
            robot_id=robot_id,
            friction_model=friction_model,
            calibration_dir=calibration_dir,
        )
        viscous_B = np.array(
            [
                get_friction_viscous_B(motor, robot_type=self.robot_type, robot_id=robot_id, friction_model=self.friction_model)
                for motor in motor_names
            ],
            dtype=float,
        )
        coulomb_Fc = np.array(
            [
                get_friction_coulomb_Fc(motor, robot_type=self.robot_type, robot_id=robot_id, friction_model=self.friction_model)
                for motor in motor_names
            ],
            dtype=float,
        )
        epsilon = np.array(
            [
                get_friction_epsilon(motor, robot_type=self.robot_type, robot_id=robot_id, friction_model=self.friction_model)
                for motor in motor_names
            ],
            dtype=float,
        )
        stribeck_Fs = np.array(
            [
                get_friction_stribeck_Fs(motor, robot_type=self.robot_type, robot_id=robot_id, friction_model=self.friction_model)
                for motor in motor_names
            ],
            dtype=float,
        )
        stribeck_vs = np.array(
            [
                get_friction_stribeck_vs(motor, robot_type=self.robot_type, robot_id=robot_id, friction_model=self.friction_model)
                for motor in motor_names
            ],
            dtype=float,
        )
        kappa = np.array(
            [
                get_friction_kappa(motor, robot_type=self.robot_type, robot_id=robot_id, friction_model=self.friction_model)
                for motor in motor_names
            ],
            dtype=float,
        )
        delta = np.array(
            [
                get_friction_delta(motor, robot_type=self.robot_type, robot_id=robot_id, friction_model=self.friction_model)
                for motor in motor_names
            ],
            dtype=float,
        )
        self.compiler.set_friction_parameters(
            viscous_B=viscous_B,
            coulomb_Fc=coulomb_Fc,
            epsilon=epsilon,
            stribeck_Fs=stribeck_Fs,
            stribeck_vs=stribeck_vs,
            kappa=kappa,
            delta=delta,
            friction_model=self.friction_model,
            robot_id=robot_id,
        )

    @property
    def friction_parameters(self) -> dict[str, np.ndarray]:
        """Return the active per-joint friction parameters loaded from calibration."""
        return {
            "viscous_B": self.compiler.friction_viscous_B,
            "coulomb_Fc": self.compiler.friction_coulomb_Fc,
            "epsilon": self.compiler.friction_epsilon,
            "stribeck_Fs": self.compiler.friction_stribeck_Fs,
            "stribeck_vs": self.compiler.friction_stribeck_vs,
            "kappa": self.compiler.friction_kappa,
            "delta": self.compiler.friction_delta,
        }

    def friction_torque(self, dq: np.ndarray, N: np.ndarray | None = None) -> np.ndarray:
        """Compute calibrated friction torque.

        When the active model uses load dependence and N is provided, dispatch to
        the load-aware friction path; otherwise use the standard velocity-only path.
        """
        if N is not None and friction_model_uses_load_dependency(self.friction_model):
            return self.compiler.compute_B_load_dep(dq, N)
        return self.compiler.compute_B(dq)

    def friction_torque_load_dep(self, dq: np.ndarray, N: np.ndarray) -> np.ndarray:
        """Compute load-dependent Stribeck friction torque B(dq, N) — Model C."""
        return self.compiler.compute_B_load_dep(dq, N)

    def friction_torque_with_static(
        self,
        dq: np.ndarray,
        N: np.ndarray,
        balance_demand: np.ndarray,
    ) -> np.ndarray:
        """Friction with smooth static-to-kinetic transition (Module B + A).

        This is the production friction call for both LPF and EKF estimators.
        It correctly handles the standstill regime where tanh(dq/ε)→0 would
        otherwise report zero friction and generate phantom τ_ext.

        See ``SymbolicDynamicsCompiler.compute_B_with_static`` for the math.

        Args:
            dq: Joint velocities (rad/s), shape (nv,).
            N:  Load proxy = G + C·dq + M·d²q, used by kinetic Stribeck term.
            balance_demand: ρ = τ_motor − G − C·dq − M·d²q
                            (computed BEFORE subtracting friction).
        Returns:
            τ_f (nv,) — blended friction, correct at both rest and speed.
        """
        return self.compiler.compute_B_with_static(
            np.asarray(dq, dtype=float),
            np.asarray(N, dtype=float),
            np.asarray(balance_demand, dtype=float),
        )

        logger.info(f"✅ SOArmDynamicsModel initialized: {robot_type}")
        logger.info(f"   DOF: nq={self.model.nq}, nv={self.model.nv}")

    def inertia(self, q: np.ndarray) -> np.ndarray:
        """
        Compute inertia matrix M(q).

        Args:
            q: Joint positions (nq,)

        Returns:
            Inertia matrix (nq, nq), symmetric positive-definite
        """
        # Route through the compiler function cache: numerical Pinocchio when
        # use_symbolic=False, the compiled CasADi function when True, or the loaded
        # code-generated .so after compile_and_load_codegen().
        return np.asarray(self.compiler.get_M_function()(q), dtype=float)

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """
        Compute gravity vector G(q).

        Args:
            q: Joint positions (nq,)

        Returns:
            Gravity vector (nq,)
        """
        # get_G_function() returns a column vector in the symbolic/codegen path; flatten
        # to (nq,) so downstream vector arithmetic matches the numerical path.
        return np.asarray(self.compiler.get_G_function()(q), dtype=float).reshape(-1)

    def coriolis(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """
        Compute Coriolis/centrifugal term C(q, dq).

        Args:
            q: Joint positions (nq,)
            dq: Joint velocities (nv,)

        Returns:
            Coriolis term (nq,)
        """
        # Symbolic path uses the exact rnea-based C·dq (replacing the numerical
        # finite-difference compute_C); both return (nq, 1) → flatten to (nq,).
        return np.asarray(self.compiler.get_C_function()(q, dq), dtype=float).reshape(-1)

    def set_motor_efficiency(self, efficiency: float) -> None:
        """Set the effective gearbox efficiency η used in current→torque conversion.

        η < 1 scales down the ideal Kt·I·N torque to match measured (known-load) joint
        torque. Must be paired with a friction set fit for the same η to stay consistent.
        """
        self.motor_efficiency = float(efficiency)

    def compute_torque_from_current(
        self, i_motor: np.ndarray, motor_names: list[str]
    ) -> np.ndarray:
        """
        Convert motor currents to joint torque magnitudes (N·m, unsigned).

        Returns unsigned magnitudes — sign must be applied by the caller
        using load_raw or velocity direction (hardware frame convention).

        The current is first clipped to the physical stall current (rejecting sensor
        glitches), then scaled by ``self.motor_efficiency`` (η, gearbox loss). The current
        clip — rather than a fixed torque clamp — keeps the bound consistent for any η and
        preserves the signal shape.
        """
        from .motor_parameters import STS3215_TORQUE_CONSTANT_mNm_PER_A, clamp_motor_current_A

        i_clamped = clamp_motor_current_A(i_motor)
        tau = np.zeros(len(motor_names))
        for i, name in enumerate(motor_names):
            if name not in self.gear_ratios:
                logger.warning(f"Motor {name} not in gear ratios; skipping")
                continue
            tau[i] = (
                i_clamped[i]
                * STS3215_TORQUE_CONSTANT_mNm_PER_A
                * (1.0 / self.gear_ratios[name])
                * self.motor_efficiency
                / 1000.0  # mNm → N·m
            )

        return tau

    def inverse_dynamics(
        self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray
    ) -> np.ndarray:
        """
        Compute joint torques via inverse dynamics: τ = M(q)·ddq + C(q,dq)·dq + G(q).

        Args:
            q: Joint positions (nq,)
            dq: Joint velocities (nv,)
            ddq: Joint accelerations (nq,)

        Returns:
            Joint torques (nq,)
        """
        M = self.inertia(q)
        G = self.gravity(q)
        C_dq = self.coriolis(q, dq)

        tau = M @ ddq + C_dq + G

        return tau

    def compile_and_load_codegen(self, cache_dir: str | Path | None = None) -> bool:
        """Generate C for G, C_dq, M, compile to .so, and load via ``casadi.external()``.

        Requires ``use_symbolic=True`` (CasADi available) and ``gcc`` on PATH. On success
        the compiler's ``_G_fn/_C_fn/_M_fn`` are replaced with the compiled fast path, so
        subsequent ``gravity()/coriolis()/inertia()`` calls use it automatically (~4.8×
        faster per docs/CODEGEN_OPTIMIZATION.md). Returns ``False`` and leaves the existing
        functions untouched if CasADi/gcc are unavailable or compilation fails.
        """
        if not self.use_symbolic or self.compiler.ca is None:
            logger.warning("compile_and_load_codegen requires use_symbolic=True with CasADi available")
            return False

        import hashlib
        import json
        import shutil
        import subprocess

        import casadi as ca

        if shutil.which("gcc") is None:
            logger.warning("gcc not found on PATH; skipping dynamics codegen")
            return False

        if cache_dir is None:
            from lerobot.utils.constants import HF_LEROBOT_HOME

            cache_dir = Path(HF_LEROBOT_HOME) / "dynamics" / self.robot_type / "codegen"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        from .symbolic_export import SymbolicDynamicsExporter

        names = ["G", "C_dq", "M"]
        so_paths = {n: cache_dir / f"{n}.so" for n in names}
        # Separate from the exporter's own manifest.json; keys the compiled .so cache.
        cache_key_path = cache_dir / "codegen_cache.json"
        urdf_hash = hashlib.sha256(Path(self.loader.urdf_path).read_bytes()).hexdigest()[:16]
        casadi_version = ca.__version__

        def _cache_valid() -> bool:
            if not cache_key_path.exists() or not all(p.exists() for p in so_paths.values()):
                return False
            try:
                m = json.loads(cache_key_path.read_text())
            except Exception:
                return False
            return m.get("urdf_hash") == urdf_hash and m.get("casadi_version") == casadi_version

        try:
            if not _cache_valid():
                # Reuse the export helper to write G.c / C_dq.c / M.c into cache_dir.
                SymbolicDynamicsExporter(self.compiler).export_c_code(cache_dir)
                for n in names:
                    src = cache_dir / f"{n}.c"
                    res = subprocess.run(
                        ["gcc", "-O3", "-shared", "-fPIC", "-o", str(so_paths[n]), str(src), "-lm"],
                        capture_output=True,
                    )
                    if res.returncode != 0:
                        raise RuntimeError(f"gcc failed for {n}: {res.stderr.decode()}")
                cache_key_path.write_text(
                    json.dumps(
                        {
                            "urdf_hash": urdf_hash,
                            "casadi_version": casadi_version,
                            "robot_type": self.robot_type,
                            "functions": names,
                        },
                        indent=2,
                    )
                )

            G_ext = ca.external("G", str(so_paths["G"]))
            C_ext = ca.external("C_dq", str(so_paths["C_dq"]))
            M_ext = ca.external("M", str(so_paths["M"]))
        except Exception as e:
            logger.warning("Dynamics codegen failed (%s); keeping numerical/symbolic path", e)
            return False

        nq = self.compiler.nq
        self.compiler._G_fn = lambda q: np.asarray(
            G_ext(ca.DM(np.asarray(q, dtype=float).flatten()))
        ).reshape(-1)
        self.compiler._C_fn = lambda q, dq: np.asarray(
            C_ext(ca.DM(np.asarray(q, dtype=float).flatten()), ca.DM(np.asarray(dq, dtype=float).flatten()))
        ).reshape(-1, 1)
        self.compiler._M_fn = lambda q: np.asarray(
            M_ext(ca.DM(np.asarray(q, dtype=float).flatten()))
        ).reshape(nq, nq)
        logger.info("✅ Code-generated dynamics loaded from %s", cache_dir)
        return True

    def print_info(self) -> None:
        """Print model configuration."""
        print("\n" + "=" * 70)
        print("SO Arm Dynamics Model")
        print("=" * 70)
        print(f"Robot type:             {self.robot_type}")
        print(f"URDF file:              {self.loader.urdf_path}")
        print(f"Configuration DOF:      {self.model.nq}")
        print(f"Velocity DOF:           {self.model.nv}")
        print(f"Symbolic compilation:   {self.use_symbolic}")
        print("\nMotor gear ratios:")
        for motor, ratio in self.gear_ratios.items():
            print(f"  {motor:20s}: {ratio:.6f}")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    # Example usage
    try:
        model = SOArmDynamicsModel(
            urdf_path="SOARM101/SO101/so101_new_calib.urdf",
            robot_type="so101_follower",
            use_symbolic=False,
        )

        model.print_info()

        # Test dynamics
        q = np.zeros(model.model.nq)
        dq = np.zeros(model.model.nv)
        ddq = np.zeros(model.model.nq)

        print("Testing dynamics computation...")
        M = model.inertia(q)
        G = model.gravity(q)
        C_dq = model.coriolis(q, dq)

        print(f"✅ M(q) shape: {M.shape}, det: {np.linalg.det(M):.6f}")
        print(f"✅ G(q) shape: {G.shape}, norm: {np.linalg.norm(G):.6f}")
        print(f"✅ C(q,dq)*dq shape: {C_dq.shape}, norm: {np.linalg.norm(C_dq):.6f}")

        # Test inverse dynamics
        tau = model.inverse_dynamics(q, dq, ddq)
        print(f"✅ Inverse dynamics τ: {tau}")

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
