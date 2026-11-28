"""Offline recompute utilities for HPI / variant dataset building.

The helpers in this module are the shared recompute core for T1-T5. They
operate only on raw motor observations and are safe to reuse in scripts that
build re-baselined datasets or evaluate replay traces.

The module exposes three layers:
- model construction helpers (``load_dynamics_model``, ``build_pinocchio_context``)
- single-frame recompute primitives (``recompute_tau_ext``, ``recompute_tcp_wrench``,
  ``recompute_tcp_wrench_local``, ``build_variant_state``)
- sequential episode helpers (``build_recompute_context``, ``iter_episode_frames``,
  ``recompute_episode_frames``)

None of these functions read stored ``estimated/*``, ``model/*``, ``tcp/*``, or
``hpi/*`` dataset columns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional

import numpy as np

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@dataclass
class PinocchioContext:
    model: Any
    data: Any
    tcp_id: int


@dataclass
class RecomputeContext:
    """Reusable recompute state for one robot / cutoff configuration."""

    model: Any
    robot_id: str
    robot_type: str = "so101_follower"
    sample_hz: float = 30.0
    velocity_filter_cutoff_hz: float = 8.0
    current_filter_cutoff_hz: float = 5.0
    acceleration_filter_cutoff_hz: float = 5.0
    pin_ctx: Optional[PinocchioContext] = None
    lpf: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        from .lpf_state_estimator import LPFEstimator

        self.lpf = LPFEstimator(
            dynamics_model=self.model,
            motor_names=MOTOR_NAMES,
            robot_type=self.robot_type,
            robot_id=self.robot_id,
            sample_hz=self.sample_hz,
            velocity_filter_cutoff_hz=self.velocity_filter_cutoff_hz,
            current_filter_cutoff_hz=self.current_filter_cutoff_hz,
            acceleration_filter_cutoff_hz=self.acceleration_filter_cutoff_hz,
        )

    def reset(self) -> None:
        self.lpf.reset()

    def step(self, frame: dict[str, np.ndarray], names: list[str], t: float) -> dict[str, np.ndarray]:
        """Recompute one frame using the sequential LPF path.

        The input frame must contain raw motor keys under ``observation.state``.
        This method uses the internal ``LPFEstimator`` so the output matches the
        re-baselined 30 Hz / 8-5-5 pipeline.
        """
        state = np.asarray(frame["observation.state"])
        idx = {name: i for i, name in enumerate(names)}

        q = np.deg2rad([state[idx[f"{motor}.pos"]] for motor in MOTOR_NAMES])
        dq_hw = np.deg2rad([state[idx[f"{motor}.vel_hw"]] for motor in MOTOR_NAMES])
        i_raw = np.asarray([state[idx[f"{motor}.current_raw"]] for motor in MOTOR_NAMES], dtype=float)
        load_raw = np.asarray([state[idx[f"{motor}.load_raw"]] for motor in MOTOR_NAMES], dtype=float)

        result = self.lpf.step(q=q, dq_hw=dq_hw, i_motor_raw=i_raw, load_raw=load_raw, t=t)
        tau_ext = np.asarray(result.tau_ext)
        wrench = recompute_tcp_wrench(tau_ext, q, pin_ctx=self.pin_ctx)

        outputs: dict[str, np.ndarray] = {
            "tau_ext": tau_ext,
            "wrench": wrench,
            "state_v0": build_variant_state(frame, names, "V0", tau_ext=None, pin_ctx=self.pin_ctx),
            "state_v1": build_variant_state(frame, names, "V1", tau_ext=tau_ext, pin_ctx=self.pin_ctx),
            "state_v2": build_variant_state(frame, names, "V2", tau_ext=tau_ext, pin_ctx=self.pin_ctx),
            "state_v3": build_variant_state(frame, names, "V3", tau_ext=tau_ext, pin_ctx=self.pin_ctx),
            "vel_rad": np.asarray(result.vel_rad),
            "current_filtered": np.asarray(result.current_filtered),
            "tau_motor": np.asarray(result.tau_motor),
            "tau_gravity": np.asarray(result.tau_gravity),
            "tau_friction": np.asarray(result.tau_friction),
            "tau_coriolis": np.asarray(result.tau_coriolis),
            "tau_inertial": np.asarray(result.tau_inertial),
            "tau_model": np.asarray(result.tau_model),
        }
        return outputs


def load_dynamics_model(robot_id: str, robot_type: str = "so101_follower"):
    from .dynamics_matrices import SOArmDynamicsModel, get_default_urdf_path

    model = SOArmDynamicsModel(urdf_path=get_default_urdf_path(robot_type), robot_type=robot_type, use_symbolic=False)
    model.set_friction_parameters(motor_names=MOTOR_NAMES, robot_id=robot_id)
    return model


def build_pinocchio_context(robot_type: str = "so101_follower") -> PinocchioContext:
    import pinocchio as pin

    from .dynamics_matrices import get_default_urdf_path

    pin_model = pin.buildModelFromUrdf(str(get_default_urdf_path(robot_type)))
    pin_data = pin_model.createData()
    tcp_id = pin_model.getFrameId("gripper_frame_link")
    return PinocchioContext(model=pin_model, data=pin_data, tcp_id=tcp_id)


def build_recompute_context(
    robot_id: str,
    robot_type: str = "so101_follower",
    *,
    sample_hz: float = 30.0,
    velocity_filter_cutoff_hz: float = 8.0,
    current_filter_cutoff_hz: float = 5.0,
    acceleration_filter_cutoff_hz: float = 5.0,
    use_pinocchio_cache: bool = True,
) -> RecomputeContext:
    model = load_dynamics_model(robot_id=robot_id, robot_type=robot_type)
    pin_ctx = build_pinocchio_context(robot_type) if use_pinocchio_cache else None
    return RecomputeContext(
        model=model,
        robot_id=robot_id,
        robot_type=robot_type,
        sample_hz=sample_hz,
        velocity_filter_cutoff_hz=velocity_filter_cutoff_hz,
        current_filter_cutoff_hz=current_filter_cutoff_hz,
        acceleration_filter_cutoff_hz=acceleration_filter_cutoff_hz,
        pin_ctx=pin_ctx,
    )


def _state_index_map(names: list[str]) -> dict[str, int]:
    return {name: i for i, name in enumerate(names)}


def _to_numpy_frame(frame: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        key: value.numpy() if hasattr(value, "numpy") else np.asarray(value)
        for key, value in frame.items()
    }


def iter_episode_frames(dataset: Any, episode_index: int) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    """Yield ``(relative_index, frame)`` pairs for one episode.

    Uses dataset metadata and the reader's absolute-to-relative mapping when the
    dataset has been filtered to a subset of episodes.
    """
    if not hasattr(dataset, "meta"):
        raise TypeError("dataset must be a LeRobotDataset-like object with a meta attribute")

    reader = dataset._ensure_reader() if hasattr(dataset, "_ensure_reader") else getattr(dataset, "reader", None)
    mapping = getattr(reader, "_absolute_to_relative_idx", None) if reader is not None else None

    episode_row = dataset.meta.episodes[episode_index]
    start_idx = int(episode_row["dataset_from_index"])
    end_idx = int(episode_row["dataset_to_index"])

    for abs_idx in range(start_idx, end_idx):
        rel_idx = mapping[abs_idx] if mapping is not None else abs_idx
        yield rel_idx, _to_numpy_frame(dataset[rel_idx])


def recompute_episode_frames(
    dataset: Any,
    episode_index: int,
    context: RecomputeContext,
    *,
    show_progress: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Recompute every frame in an episode and return the per-frame outputs."""
    context.reset()
    names = list(dataset.meta.names["observation.state"])
    episode_row = dataset.meta.episodes[episode_index]
    total = int(episode_row["length"])

    frame_iter: Iterable[tuple[int, dict[str, np.ndarray]]] = iter_episode_frames(dataset, episode_index)
    if show_progress:
        from tqdm.auto import tqdm

        frame_iter = tqdm(frame_iter, total=total, desc=f"episode {episode_index}")

    outputs: list[dict[str, np.ndarray]] = []
    for rel_idx, frame in frame_iter:
        timestamp = float(frame.get("timestamp", rel_idx / context.sample_hz))
        result = context.step(frame, names, t=timestamp)
        result["rel_idx"] = np.asarray(rel_idx)
        outputs.append(result)
    return outputs


def recompute_tau_ext(
    frame: dict[str, np.ndarray],
    names: list[str],
    model: Any,
    level: str,
    *,
    cutoff_vel: float = 8.0,
    cutoff_accel: float = 5.0,
    cutoff_cur: float = 5.0,
    rate_hz: float = 30.0,
) -> np.ndarray:
    """Recompute signed joint external torques for a single frame.

    This is a stateless approximation used for quick checks and one-off
    computations. For the full 30 Hz / 8-5-5 offline path, use
    :class:`RecomputeContext` and :func:`recompute_episode_frames`.
    """
    idx = _state_index_map(names)
    state = np.asarray(frame["observation.state"])

    q = np.deg2rad([state[idx[f"{m}.pos"]] for m in MOTOR_NAMES])
    dq_hw = np.deg2rad([state[idx[f"{m}.vel_hw"]] for m in MOTOR_NAMES])
    i_raw = np.asarray([state[idx[f"{m}.current_raw"]] for m in MOTOR_NAMES], dtype=float)
    load_raw = np.asarray([state[idx[f"{m}.load_raw"]] for m in MOTOR_NAMES], dtype=float)

    # Stateless approximation: use raw hardware velocity as dq when no LPF history is available.
    dq = np.asarray(dq_hw, dtype=float)

    from .motor_parameters import STS3215_CURRENT_RAW_TO_mA, SO101_FOLLOWER_FRICTION_DEFAULTS as D, infer_motor_torque_sign

    i_A = np.abs(i_raw) * STS3215_CURRENT_RAW_TO_mA / 1000.0
    tau_mag = model.compute_torque_from_current(i_A, MOTOR_NAMES)
    sign = infer_motor_torque_sign(load_raw, dq, len(MOTOR_NAMES))
    sign[sign == 0] = np.sign(model.gravity(np.asarray(q)))[sign == 0]
    tau_motor = tau_mag * sign

    G = model.gravity(np.asarray(q))

    if level == "L0":
        return tau_motor - G

    C = model.coriolis(np.asarray(q), dq)

    if level == "L1":
        B_urdf = D["viscous_B"] * dq + D["coulomb_Fc"] * np.tanh(dq / D["epsilon"])
        return tau_motor - G - C - B_urdf

    N = C + G
    B = model.friction_torque(dq, N)
    return tau_motor - G - C - B


def recompute_tcp_wrench(
    tau_ext_6: np.ndarray,
    q_rad: np.ndarray,
    robot_type: str = "so101_follower",
    lam: float = 0.05,
    pin_ctx: Optional[PinocchioContext] = None,
) -> np.ndarray:
    """Recompute TCP wrench from joint external torques using Pinocchio."""
    import pinocchio as pin

    from .dynamics_matrices import get_default_urdf_path
    from .tcp_wrench_processor import _dls_wrench

    if pin_ctx is None:
        pin_model = pin.buildModelFromUrdf(str(get_default_urdf_path(robot_type)))
        pin_data = pin_model.createData()
        tcp_id = pin_model.getFrameId("gripper_frame_link")
    else:
        pin_model = pin_ctx.model
        pin_data = pin_ctx.data
        tcp_id = pin_ctx.tcp_id

    pin.computeJointJacobians(pin_model, pin_data, np.asarray(q_rad))
    J = pin.getFrameJacobian(pin_model, pin_data, tcp_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    return _dls_wrench(J, np.asarray(tau_ext_6), lam)


def recompute_tcp_wrench_local(
    tau_ext_6: np.ndarray,
    q_rad: np.ndarray,
    robot_type: str = "so101_follower",
    lam: float = 0.05,
    pin_ctx: Optional[PinocchioContext] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute the TCP wrench in both world and gripper-frame axes.

    Same numerics as :class:`TCPWrenchProcessorStep` (DLS + ``wrench_world_to_local``),
    without the zero-load wrench tare, matching :func:`recompute_tcp_wrench`.

    Returns:
        ``(wrench_world, wrench_local)``, each shape (6,), [fx, fy, fz (N), tx, ty, tz (N·m)].
    """
    import pinocchio as pin

    from .tcp_wrench_processor import wrench_world_to_local

    if pin_ctx is None:
        pin_ctx = build_pinocchio_context(robot_type)

    wrench_world = recompute_tcp_wrench(tau_ext_6, q_rad, lam=lam, pin_ctx=pin_ctx)
    # recompute_tcp_wrench ran forward kinematics for q_rad on pin_ctx.data.
    tcp_placement = pin.updateFramePlacement(pin_ctx.model, pin_ctx.data, pin_ctx.tcp_id)
    return wrench_world, wrench_world_to_local(wrench_world, tcp_placement.rotation)


def variant_tau_ext(
    tau_motor: np.ndarray,
    tau_gravity: np.ndarray,
    tau_coriolis: np.ndarray,
    tau_friction: np.ndarray,
    level: str,
) -> np.ndarray:
    """Joint external torque (N·m, shape (6,)) at a dynamics-ladder level.

    L0 = τ_motor − G; L2 = τ_motor − G − C − B (calibrated friction). The inertial
    term M·d²q is not subtracted at either level (E024 ladder definition).
    """
    if level == "L0":
        return np.asarray(tau_motor) - np.asarray(tau_gravity)
    if level == "L2":
        return np.asarray(tau_motor) - np.asarray(tau_gravity) - np.asarray(tau_coriolis) - np.asarray(tau_friction)
    raise ValueError(f"Unknown level {level!r}")


def assemble_v4_state(
    pos_6_deg: np.ndarray,
    gripper_vel_deg_s: float,
    tau_ext: np.ndarray,
    pin_ctx: Optional[PinocchioContext] = None,
) -> np.ndarray:
    """V4 state, shape (15,), float32.

    Layout: [6 joint pos (deg), gripper τ_ext (N·m), gripper q (rad), gripper dq (rad/s),
    fx, fy, fz (N), tx, ty, tz (N·m) in gripper_frame_link axes]. Identical to V2 except
    the last six values are the gripper-frame wrench instead of the world-frame one.
    Shared by the offline builder and the deploy-time VariantObsProcessorStep.
    """
    pos_6_deg = np.asarray(pos_6_deg, dtype=np.float64)
    _, wrench_local = recompute_tcp_wrench_local(np.asarray(tau_ext), np.deg2rad(pos_6_deg), pin_ctx=pin_ctx)
    g_idx = MOTOR_NAMES.index("gripper")
    hpi_9 = np.asarray(
        [tau_ext[g_idx], np.deg2rad(pos_6_deg[g_idx]), np.deg2rad(gripper_vel_deg_s), *wrench_local],
        dtype=np.float32,
    )
    return np.concatenate([pos_6_deg.astype(np.float32), hpi_9])


def build_variant_state(
    frame: dict[str, np.ndarray],
    names: list[str],
    variant: str,
    tau_ext: Optional[np.ndarray],
    pin_ctx: Optional[PinocchioContext] = None,
) -> np.ndarray:
    """Build flattened variant state vectors V0/V1/V2/V3/V4 as specified in the plan."""
    idx = _state_index_map(names)
    state = np.asarray(frame["observation.state"])
    pos_6 = np.asarray([state[idx[f"{m}.pos"]] for m in MOTOR_NAMES], dtype=np.float32)

    if variant == "V0":
        return pos_6
    if tau_ext is None:
        raise ValueError(f"tau_ext required for {variant}")
    if variant == "V1":
        return np.concatenate([pos_6, np.asarray(tau_ext, dtype=np.float32)])
    if variant == "V4":
        return assemble_v4_state(
            np.asarray([state[idx[f"{m}.pos"]] for m in MOTOR_NAMES]),
            float(state[idx["gripper.vel_hw"]]),
            tau_ext,
            pin_ctx=pin_ctx,
        )
    if variant not in {"V2", "V3"}:
        raise ValueError(f"Unknown variant: {variant!r}")

    q_rad = np.deg2rad([state[idx[f"{m}.pos"]] for m in MOTOR_NAMES])
    wrench = recompute_tcp_wrench(tau_ext, q_rad, pin_ctx=pin_ctx)
    g_idx = MOTOR_NAMES.index("gripper")
    hpi_9 = np.asarray(
        [
            tau_ext[g_idx],
            np.deg2rad(state[idx["gripper.pos"]]),
            np.deg2rad(state[idx["gripper.vel_hw"]]),
            *wrench,
        ],
        dtype=np.float32,
    )
    return np.concatenate([pos_6, hpi_9])
