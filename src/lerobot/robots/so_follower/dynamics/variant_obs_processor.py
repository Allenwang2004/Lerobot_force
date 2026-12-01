"""T5 — Eval-time observation processor for flat variant state.

Assembles ``observation.state`` from live robot signals using an internal LPF
and the Pinocchio TCP wrench, mirroring the offline dataset builders. The LPF
cutoffs are configurable and must match the builder that produced the training
dataset (``hpi_build_wiping_variants.py``: velocity 8 / acceleration 8 / current 5 Hz).

Variants
--------
  V0: [6× pos]               (6,)   — position only, no LPF
  V1: [6× pos, 6× τ_ext]    (12,)  — joint torques @ L2 (calibrated Stribeck)
  V2: [6× pos, 9× HPI]      (15,)  — Cartesian HPI @ L2
  V3: [6× pos, 9× HPI]      (15,)  — Cartesian HPI @ L0 (gravity only)
  V4: [6× pos, 9× HPI]      (15,)  — like V2, wrench in gripper_frame_link axes

Usage in rollout
----------------
Add ``--variant=V2`` (or V1/V3/V4) to ``lerobot-rollout``. The flag is wired in
``build_rollout_context``; this step is appended to the
``robot_observation_processor`` pipeline automatically.

Dry-run test (no robot required)::

    conda run -n lerobot python scripts/hpi_test_variant_obs_processor.py
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import ObservationProcessorStep, RobotObservation

from .offline_recompute import (
    MOTOR_NAMES,
    assemble_v4_state,
    build_recompute_context,
    recompute_tcp_wrench,
    variant_tau_ext,
)

logger = logging.getLogger(__name__)

_VARIANT_DIM: dict[str, int] = {"V0": 6, "V1": 12, "V2": 15, "V3": 15, "V4": 15}
# Dynamics fidelity level for τ_ext: L2 = calibrated Stribeck, L0 = gravity only
_VARIANT_LEVEL: dict[str, str | None] = {"V0": None, "V1": "L2", "V2": "L2", "V3": "L0", "V4": "L2"}


@dataclass
class VariantObsProcessorStep(ObservationProcessorStep):
    """Eval-time flat-state assembler for HPI policy variants.

    Runs an internal LPF on raw motor signals and assembles
    ``observation.state`` to match the training-time variant layout.

    Place this step last in the ``robot_observation_processor`` pipeline
    so it can read raw motor keys written by the robot driver.

    The assembled ``observation.state`` is written as an ``np.ndarray``
    so that ``build_dataset_frame`` picks it up directly (bypassing the
    name-based concatenation path which only covers the 6 pos columns).
    """

    variant: str = "V0"
    robot_id: str = ""
    robot_type: str = "so101_follower"
    sample_hz: float = 30.0
    # LPF cutoffs (Hz). Defaults match hpi_build_wiping_variants.py (8/8/5).
    velocity_filter_cutoff_hz: float = 8.0
    acceleration_filter_cutoff_hz: float = 8.0
    current_filter_cutoff_hz: float = 5.0

    _ctx: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.variant not in _VARIANT_DIM:
            raise ValueError(
                f"Unknown variant {self.variant!r}. Valid: {sorted(_VARIANT_DIM)}"
            )
        dim = _VARIANT_DIM[self.variant]

        if self.variant == "V0":
            logger.info("VariantObsProcessorStep: variant=V0 dim=6 (pos-only, no LPF)")
            return

        if not self.robot_id:
            raise ValueError(
                f"VariantObsProcessorStep(variant={self.variant!r}) requires robot_id "
                "for friction calibration lookup"
            )
        self._ctx = build_recompute_context(
            robot_id=self.robot_id,
            robot_type=self.robot_type,
            sample_hz=self.sample_hz,
            velocity_filter_cutoff_hz=self.velocity_filter_cutoff_hz,
            current_filter_cutoff_hz=self.current_filter_cutoff_hz,
            acceleration_filter_cutoff_hz=self.acceleration_filter_cutoff_hz,
        )
        level = _VARIANT_LEVEL[self.variant]
        logger.info(
            "VariantObsProcessorStep: variant=%s dim=%d level=%s LPF vel/acc/cur=%.1f/%.1f/%.1f Hz robot_id=%s",
            self.variant, dim, level, self.velocity_filter_cutoff_hz,
            self.acceleration_filter_cutoff_hz, self.current_filter_cutoff_hz, self.robot_id,
        )

    def reset(self) -> None:
        """Reset the internal LPF state (call between episodes)."""
        if self._ctx is not None:
            self._ctx.reset()

    def transform_features(
        self,
        features: dict[PipelineFeatureType, dict[str, PolicyFeature]],
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Override ``observation.state`` shape to match the variant dimension."""
        dim = _VARIANT_DIM[self.variant]
        obs_features = features.setdefault(PipelineFeatureType.OBSERVATION, {})
        obs_features["observation.state"] = PolicyFeature(
            type=FeatureType.STATE, shape=(dim,)
        )
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        """Assemble and inject variant-specific ``observation.state``."""
        pos_6 = np.array(
            [float(obs[f"{m}.pos"]) for m in MOTOR_NAMES], dtype=np.float32
        )

        if self.variant == "V0":
            obs["observation.state"] = pos_6
            return obs

        # ── Raw motor signals for the LPF ──────────────────────────────────
        q = np.deg2rad(pos_6.astype(np.float64))
        dq_hw = np.deg2rad(np.array(
            [float(obs.get(f"{m}.vel_hw", obs.get(f"{m}.vel", 0.0))) for m in MOTOR_NAMES],
            dtype=np.float64,
        ))
        i_raw = np.array(
            [float(obs.get(f"{m}.current_raw", 0.0)) for m in MOTOR_NAMES], dtype=np.float64
        )
        load_raw = np.array(
            [float(obs.get(f"{m}.load_raw", 0.0)) for m in MOTOR_NAMES], dtype=np.float64
        )

        t = time.perf_counter()
        result = self._ctx.lpf.step(q=q, dq_hw=dq_hw, i_motor_raw=i_raw, load_raw=load_raw, t=t)

        tau_motor = np.asarray(result.tau_motor)
        tau_gravity = np.asarray(result.tau_gravity)

        if self.variant == "V4":
            # Same τ_ext definition and assembly as the offline builder (no M·d²q term).
            tau_ext_v4 = variant_tau_ext(
                tau_motor, tau_gravity, result.tau_coriolis, result.tau_friction, "L2"
            )
            gripper_vel = float(obs.get("gripper.vel_hw", obs.get("gripper.vel", 0.0)))
            obs["observation.state"] = assemble_v4_state(
                pos_6, gripper_vel, tau_ext_v4, pin_ctx=self._ctx.pin_ctx
            )
            return obs

        # result.tau_ext is already L2 (tau_motor - G - C - B_calibrated)
        tau_ext_L2 = np.asarray(result.tau_ext)

        level = _VARIANT_LEVEL[self.variant]
        tau_ext = tau_motor - tau_gravity if level == "L0" else tau_ext_L2

        if self.variant == "V1":
            obs["observation.state"] = np.concatenate(
                [pos_6, tau_ext.astype(np.float32)]
            )
            return obs

        # ── V2 / V3: 15D = [6 pos, 9 HPI] ─────────────────────────────────
        wrench = recompute_tcp_wrench(tau_ext, q, pin_ctx=self._ctx.pin_ctx)
        g_idx = MOTOR_NAMES.index("gripper")
        gripper_vel = float(obs.get("gripper.vel_hw", obs.get("gripper.vel", 0.0)))
        hpi_9 = np.array(
            [
                tau_ext[g_idx],
                np.deg2rad(float(obs["gripper.pos"])),
                np.deg2rad(gripper_vel),
                *wrench,
            ],
            dtype=np.float32,
        )
        obs["observation.state"] = np.concatenate([pos_6, hpi_9])
        return obs
