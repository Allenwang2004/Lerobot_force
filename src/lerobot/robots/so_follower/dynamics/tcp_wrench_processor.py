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

"""TCP wrench estimator — downstream processor step.

Converts estimated joint torques (tau_ext) to end-effector wrench via the
Pinocchio frame Jacobian:

    wrench = (J^T)^+ @ tau_ext

where J is the 6×n spatial Jacobian at the TCP frame expressed in
LOCAL_WORLD_ALIGNED frame (world-orientation, TCP origin), and (J^T)^+ is
its Moore–Penrose pseudo-inverse.

Reads:    {motor}.estimated/tau_ext  (N·m) — external torque estimate
          {motor}.pos                (deg) — joint positions
          {gripper}.vel_hw               (deg/s) — gripper velocity

Publishes (standard TCP wrench):
  tcp/wrench/fx, fy, fz      — force (N) in world frame
  tcp/wrench/tx, ty, tz      — torque (N·m) in world frame

Publishes (gripper-frame wrench, when ``publish_local_wrench``):
  tcp/wrench_local/fx, fy, fz — force (N) in gripper_frame_link axes
  tcp/wrench_local/tx, ty, tz — torque (N·m) about the TCP origin, gripper axes
  tcp/press_force             — press_axis_sign × wrench_local/fz (N); positive
                                when the tool pushes along its +z (wrist → tip)

Publishes (HPI / policy-input signals):
  hpi/gripper/tau_ext        — gripper external torque (N·m); proxy for grip force
  hpi/gripper/q              — gripper aperture (rad)
  hpi/gripper/dq             — gripper velocity (rad/s)
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    ObservationProcessorStep,
    ProcessorStepRegistry,
    RobotObservation,
)

from .dynamics_matrices import SOArmDynamicsModel, get_default_urdf_path

logger = logging.getLogger(__name__)


def _dls_wrench(J: np.ndarray, tau_ext: np.ndarray, lam: float = 0.05) -> np.ndarray:
    """Damped least-squares TCP wrench: wrench = J @ (J^T J + λ²I)^{-1} τ_ext.

    Kept as a module-level helper so other offline recompute tooling can
    reuse the exact same numerical routine.
    """
    n = J.shape[1]
    return J @ np.linalg.solve(J.T @ J + lam**2 * np.eye(n), tau_ext)

def wrench_world_to_local(wrench_world: np.ndarray, rotation_world_from_tcp: np.ndarray) -> np.ndarray:
    """Rotate a LOCAL_WORLD_ALIGNED TCP wrench into the TCP frame's own axes.

    Args:
        wrench_world: shape (6,), [fx, fy, fz (N), tx, ty, tz (N·m)] in world axes,
            torque taken about the TCP origin.
        rotation_world_from_tcp: shape (3, 3), ``data.oMf[tcp_id].rotation``.

    Returns:
        shape (6,), the same wrench expressed in TCP axes: f_local = Rᵀ f_world,
        τ_local = Rᵀ τ_world. No translation term is needed because both wrenches
        are taken about the same point (the TCP origin).
    """
    wrench_world = np.asarray(wrench_world, dtype=float)
    rotation_t = np.asarray(rotation_world_from_tcp, dtype=float).T
    return np.concatenate([rotation_t @ wrench_world[:3], rotation_t @ wrench_world[3:]])


# Ordered signal names for the 9-dimensional HPI vector.
# These are the obs-dict keys written by this processor; used both in
# transform_features() to declare the grouped dataset feature and in
# build_dataset_frame() to assemble the vector from individual scalars.
_HPI_SIGNAL_NAMES: list[str] = [
    "hpi/gripper/tau_ext",
    "hpi/gripper/q",
    "hpi/gripper/dq",
    "tcp/wrench/fx",
    "tcp/wrench/fy",
    "tcp/wrench/fz",
    "tcp/wrench/tx",
    "tcp/wrench/ty",
    "tcp/wrench/tz",
]


@ProcessorStepRegistry.register("tcp_wrench_estimation")
@dataclass
class TCPWrenchProcessorStep(ObservationProcessorStep):
    """Estimate end-effector wrench from estimated joint torques.

    Uses the Pinocchio frame Jacobian at the ``tcp_frame`` to project
    ``estimated/tau_ext`` values into the TCP force/torque space.

    Published obs keys:
      tcp/wrench/fx, fy, fz  — force (N) in world frame
      tcp/wrench/tx, ty, tz  — torque (N·m) in world frame
      hpi/gripper/tau_ext    — gripper external torque (N·m)
      hpi/gripper/q          — gripper aperture (rad)
      hpi/gripper/dq         — gripper velocity (rad/s)
      tcp/wrench_local/*     — wrench in gripper_frame_link axes (if publish_local_wrench)
      tcp/press_force        — press_axis_sign × wrench_local/fz (N)
    """

    motor_names: list[str] = field(default_factory=list)
    urdf_path: str = ""
    robot_type: str = "so101_follower"
    # When set, the zero-load TCP wrench tare ({robot_id}_tau_ext_tare.json,
    # key "tcp_wrench_tare") is auto-loaded and subtracted from the published
    # wrench. Produced by scripts/hpi_tare_zero_load.py.
    robot_id: Optional[str] = None
    apply_wrench_tare: bool = True
    base_dir: Optional[str] = None
    # "gripper_frame_link" is the dedicated TCP reference frame in the SO-101 URDF
    # (fixed joint at fingertip, rpy="0 π 0" relative to gripper_link, id=15).
    # Using LOCAL_WORLD_ALIGNED, the frame's local orientation does not affect the
    # computed wrench — forces are always expressed in the world frame.
    tcp_frame: str = "gripper_frame_link"
    # Damping factor λ for the damped least-squares pseudo-inverse.
    # Prevents TCP wrench from blowing up near kinematic singularities (arm fully
    # extended, wrist pointing straight down, etc.).  Larger λ → more damping,
    # smaller wrench magnitudes but better numerical stability.
    dls_lambda: float = 0.05
    # Also publish the wrench in gripper_frame_link axes and the scalar press force.
    publish_local_wrench: bool = True
    # press_force = press_axis_sign × wrench_local/fz.
    # τ_ext = τ_motor − τ_model, so the published wrench is the force the ROBOT applies
    # to the environment (a held weight gives +fz in world; the weight-validation
    # scripts use m = fz / g). Pushing the tool into a surface along its +z therefore
    # gives a positive local fz, hence the default +1. Confirm on hardware (Phase 2).
    press_axis_sign: float = 1.0

    _model: Optional[SOArmDynamicsModel] = field(default=None, init=False, repr=False)
    _pin_model: Optional[object] = field(default=None, init=False, repr=False)
    _pin_data: Optional[object] = field(default=None, init=False, repr=False)
    _tcp_frame_id: Optional[int] = field(default=None, init=False, repr=False)
    _wrench_tare: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        try:
            self._initialize()
        except Exception as e:
            logger.error("TCPWrenchProcessorStep init failed: %s", e)

    def _initialize(self):
        if self._initialized:
            return

        if self.urdf_path:
            urdf_path = Path(self.urdf_path)
            base_dir = Path(self.base_dir) if self.base_dir else Path(__file__).parent.parent
            if not urdf_path.is_absolute():
                urdf_path = base_dir / urdf_path
        else:
            urdf_path = get_default_urdf_path(self.robot_type)

        if not urdf_path.exists():
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        import pinocchio as pin

        self._pin_model = pin.buildModelFromUrdf(str(urdf_path))
        self._pin_data  = self._pin_model.createData()
        nframes = self._pin_model.nframes

        def _find_frame(name: str) -> int | None:
            fid = self._pin_model.getFrameId(name)
            return fid if fid < nframes else None

        # Try the requested frame, then fall back through common TCP names.
        frame_id = _find_frame(self.tcp_frame)
        resolved_name = self.tcp_frame
        if frame_id is None:
            for candidate in ("gripper_frame_link", "gripper_link", "end_effector", "tool0"):
                frame_id = _find_frame(candidate)
                if frame_id is not None:
                    resolved_name = candidate
                    logger.info(
                        "TCPWrenchProcessorStep: frame '%s' not found; using '%s' instead",
                        self.tcp_frame, resolved_name,
                    )
                    break

        if frame_id is None:
            frame_names = [self._pin_model.frames[i].name for i in range(nframes)]
            logger.warning(
                "TCPWrenchProcessorStep: no valid TCP frame found (tried '%s' + fallbacks). "
                "Available frames: %s",
                self.tcp_frame, frame_names,
            )
            self._initialized = False
            return

        self._tcp_frame_id = frame_id

        # Zero-load wrench tare (optional, per robot_id; see hpi_tare_zero_load.py)
        if self.apply_wrench_tare and self.robot_id:
            try:
                from .friction_calibration import load_tcp_wrench_tare
                wrench_tare = load_tcp_wrench_tare(self.robot_id)
                if wrench_tare is not None:
                    self._wrench_tare = np.asarray(wrench_tare, dtype=float)
                    logger.info(
                        "Loaded zero-load TCP wrench tare for robot.id=%s: %s",
                        self.robot_id, np.round(self._wrench_tare, 4).tolist(),
                    )
            except Exception as _e:
                logger.warning("Could not load TCP wrench tare: %s", _e)

        logger.info("✅ TCPWrenchProcessorStep initialized (frame=%s, id=%d)", resolved_name, frame_id)
        self._initialized = True

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        obs = features.get(PipelineFeatureType.OBSERVATION, {})
        # Individual scalars — folded into observation.state (used by smoke-test baseline).
        for component in ("fx", "fy", "fz", "tx", "ty", "tz"):
            obs[f"tcp/wrench/{component}"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs["hpi/gripper/tau_ext"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs["hpi/gripper/q"]       = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs["hpi/gripper/dq"]      = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        if self.publish_local_wrench:
            for component in ("fx", "fy", "fz", "tx", "ty", "tz"):
                obs[f"tcp/wrench_local/{component}"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
            obs["tcp/press_force"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        # Grouped vector feature — emitted as its own observation.hpi (9,) dataset column
        # so that delta_timestamps can window it independently.
        obs["hpi"] = PolicyFeature(
            type=FeatureType.STATE,
            shape=(9,),
            names=list(_HPI_SIGNAL_NAMES),
        )
        return features

    def observation(self, obs: RobotObservation) -> RobotObservation:
        if not self._initialized:
            return obs

        try:
            import pinocchio as pin

            q = np.deg2rad(np.array([
                float(obs.get(f"{motor}.pos", 0.0)) for motor in self.motor_names
            ]))
            tau_ext = np.array([
                float(obs.get(f"{motor}.estimated/tau_ext", 0.0))
                for motor in self.motor_names
            ])

            # Compute frame Jacobian at current configuration
            pin.computeJointJacobians(self._pin_model, self._pin_data, q)
            J = pin.getFrameJacobian(
                self._pin_model,
                self._pin_data,
                self._tcp_frame_id,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            )

            # Compute wrench using the shared damped least-squares helper.
            wrench = _dls_wrench(J, tau_ext, self.dls_lambda)

            # Zero-load tare: the upstream joint tare zeroes per-joint τ_ext, but the
            # pose-dependent Jacobian projection leaves a wrench-space residual mean —
            # subtract the wrench tare measured on the joint-tared signal.
            if self._wrench_tare is not None:
                wrench = wrench - self._wrench_tare

            obs["tcp/wrench/fx"] = float(wrench[0])
            obs["tcp/wrench/fy"] = float(wrench[1])
            obs["tcp/wrench/fz"] = float(wrench[2])
            obs["tcp/wrench/tx"] = float(wrench[3])
            obs["tcp/wrench/ty"] = float(wrench[4])
            obs["tcp/wrench/tz"] = float(wrench[5])

            if self.publish_local_wrench:
                # computeJointJacobians already ran forward kinematics; this only
                # composes the TCP frame placement from its parent joint.
                tcp_placement = pin.updateFramePlacement(self._pin_model, self._pin_data, self._tcp_frame_id)
                wrench_local = wrench_world_to_local(wrench, tcp_placement.rotation)
                for i, component in enumerate(("fx", "fy", "fz", "tx", "ty", "tz")):
                    obs[f"tcp/wrench_local/{component}"] = float(wrench_local[i])
                obs["tcp/press_force"] = float(self.press_axis_sign * wrench_local[2])

            # Gripper HPI signals — use the last motor whose name contains "gripper"
            _gripper = next(
                (m for m in reversed(self.motor_names) if "gripper" in m.lower()),
                self.motor_names[-1] if self.motor_names else None,
            )
            if _gripper is not None:
                obs["hpi/gripper/tau_ext"] = float(obs.get(f"{_gripper}.estimated/tau_ext", 0.0))
                obs["hpi/gripper/q"]       = float(obs.get(f"{_gripper}.pos",    0.0)) * (np.pi / 180.0)
                obs["hpi/gripper/dq"]      = float(obs.get(f"{_gripper}.vel_hw", 0.0)) * (np.pi / 180.0)

        except Exception:
            logger.exception("TCPWrenchProcessorStep: error computing wrench")

        return obs
