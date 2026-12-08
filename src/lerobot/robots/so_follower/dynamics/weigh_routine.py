"""Scripted weighing motion for a held payload (docs/project/TODO_weight_sorting.md, phase A).

E032 showed that a payload is invisible while the arm is still (the gearbox holds the
load) and that hand-teleoperated up/down strokes give a biased, direction-dependent and
poorly repeatable reading. This module replaces the hand motion with a fixed one:

    weigh pose (bottom) --up--> bottom + stroke_height_m --down--> bottom   (x n_strokes)

Only shoulder_lift and elbow_flex move; the other joints, including the gripper, keep
their commanded value. Each stroke runs at constant joint velocity, and the first
``edge_s`` of every stroke is dropped from the statistics (acceleration, gear lash).

Two vertical-force features are logged per frame (both N, world up positive, same sign
convention as ``tcp/wrench/fz``):

    fz        tcp/wrench/fz from the estimator pipeline (all six joints, damped LS)
    fz_slef   least squares over shoulder_lift and elbow_flex only:
              fz_slef = (Jz_sl * tau_sl + Jz_ef * tau_ef) / (Jz_sl^2 + Jz_ef^2)
              where Jz_j = d(TCP z)/d(q_j) (m/rad) and tau_j is the estimated tau_ext (N*m)

On the E032 recordings fz_slef was the more session-stable of the two (offline check,
2026-12-01, 8 picks of one 123.5 g item); which one to classify on is decided in E033.

The weight is never reported as grams here: the reading is biased (~2.7x to 4.6x on
E032), so a run is compared against an empty-gripper run and against baseline-item runs
recorded in the same session.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
STROKE_JOINTS = ("shoulder_lift", "elbow_flex")
FEATURES = ("fz", "fz_slef")

PHASE_HOLD = "hold"
PHASE_UP = "up"
PHASE_DOWN = "down"


@dataclass
class WeighRoutineConfig:
    """Motion and statistics settings of one weighing run.

    Defaults are first-try values for E033, not tuned on hardware.
    """

    stroke_height_m: float = 0.10  # vertical TCP travel of one stroke (TODO A1: 10-15 cm)
    stroke_duration_s: float = 1.5  # time of one up (or down) stroke
    n_strokes: int = 3  # number of up+down pairs
    hold_s: float = 0.5  # pause at the bottom and at the top of every stroke
    edge_s: float = 0.25  # dropped from the start of every up/down stroke
    warmup_s: float = 2.0  # still at the weigh pose before the first stroke (estimator settles)
    approach_speed_deg_s: float = 20.0  # joint speed limit when moving to the weigh pose
    # The strokes move only the shoulder: the elbow stays still for the whole weighing, so its
    # torque reading depends on which way it last moved (gear friction holds part of the load,
    # E032). Every weighing therefore brings the elbow into the weigh pose from a LARGER angle
    # (as the move from the home pose does): starting below target + this, it first goes there.
    # 2026-12-08, plan B: arriving from below read 50 g as lighter than 30 g. 0 disables.
    elbow_approach_from_deg: float = 8.0
    fps: float = 30.0
    ik_max_iter: int = 50
    ik_tol_m: float = 1e-4


ELBOW = "elbow_flex"


def approach_waypoints(start_deg: np.ndarray, target_deg: np.ndarray, elbow_from_deg: float) -> list[np.ndarray]:
    """Waypoints (6,) deg from ``start_deg`` to ``target_deg`` so the elbow arrives from above.

    One waypoint (the target) when the elbow already starts at least ``elbow_from_deg`` above
    its target angle; otherwise first the target with the elbow ``elbow_from_deg`` higher.
    """
    target = np.asarray(target_deg, dtype=float)
    k = ARM_JOINTS.index(ELBOW)
    if elbow_from_deg <= 0 or float(np.asarray(start_deg, dtype=float)[k]) >= target[k] + elbow_from_deg:
        return [target]
    via = target.copy()
    via[k] += elbow_from_deg
    return [via, target]


# ---------------------------------------------------------------------------
# Pure functions (no hardware)
# ---------------------------------------------------------------------------


def tcp_jacobian_z(q_deg: np.ndarray, pin_ctx: Any) -> tuple[np.ndarray, np.ndarray]:
    """TCP position and world-aligned linear Jacobian of ``gripper_frame_link``.

    Args:
        q_deg: (6,) joint positions in degrees, motor order of ``ARM_JOINTS`` + gripper.
        pin_ctx: ``PinocchioContext`` from ``offline_recompute.build_pinocchio_context``.

    Returns:
        position (3,) in m, and linear Jacobian (3, nv) in m/rad.
    """
    import pinocchio as pin

    q = np.deg2rad(np.asarray(q_deg, dtype=float))
    pin.computeJointJacobians(pin_ctx.model, pin_ctx.data, q)
    pin.updateFramePlacements(pin_ctx.model, pin_ctx.data)
    pos = pin_ctx.data.oMf[pin_ctx.tcp_id].translation.copy()
    jac = pin.getFrameJacobian(pin_ctx.model, pin_ctx.data, pin_ctx.tcp_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    return pos, jac[:3].copy()


def solve_stroke_top(q_bottom_deg: np.ndarray, height_m: float, pin_ctx: Any, cfg: WeighRoutineConfig) -> np.ndarray:
    """Joint positions (deg) that raise the TCP by ``height_m`` straight up from ``q_bottom_deg``.

    Only shoulder_lift and elbow_flex change (Gauss-Newton on the TCP position). With
    shoulder_pan fixed the target lies in the reachable plane, so the residual should
    vanish; a ValueError is raised if it does not.
    """
    idx = [ARM_JOINTS.index(j) for j in STROKE_JOINTS]
    q = np.asarray(q_bottom_deg, dtype=float).copy()
    p0, _ = tcp_jacobian_z(q, pin_ctx)
    target = p0 + np.array([0.0, 0.0, height_m])
    err = np.inf
    for _ in range(cfg.ik_max_iter):
        p, jac = tcp_jacobian_z(q, pin_ctx)
        residual = target - p
        err = float(np.linalg.norm(residual))
        if err < cfg.ik_tol_m:
            break
        dq_rad, *_ = np.linalg.lstsq(jac[:, idx], residual, rcond=None)
        q[idx] += np.rad2deg(dq_rad)
    if err >= cfg.ik_tol_m:
        raise ValueError(f"Stroke IK did not converge (residual {err * 1000:.2f} mm); lower stroke_height_m")
    lower = np.rad2deg(pin_ctx.model.lowerPositionLimit[: len(q)])
    upper = np.rad2deg(pin_ctx.model.upperPositionLimit[: len(q)])
    for i in idx:
        if not lower[i] <= q[i] <= upper[i]:
            raise ValueError(f"Stroke top {ARM_JOINTS[i]}={q[i]:.1f} deg is outside the URDF limits "
                             f"[{lower[i]:.1f}, {upper[i]:.1f}]; choose another weigh pose or a shorter stroke")
    return q


def build_stroke_trajectory(
    q_bottom_deg: np.ndarray, q_top_deg: np.ndarray, cfg: WeighRoutineConfig
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Per-frame joint targets for warm-up + ``n_strokes`` up/down pairs.

    Returns:
        targets (T, 6) in deg, phases (T,) in {hold, up, down}, stroke index (T,) (-1 while holding).
    """
    q_bottom = np.asarray(q_bottom_deg, dtype=float)
    q_top = np.asarray(q_top_deg, dtype=float)
    n_hold = int(round(cfg.hold_s * cfg.fps))
    n_move = max(2, int(round(cfg.stroke_duration_s * cfg.fps)))
    ramp = np.linspace(0.0, 1.0, n_move + 1)[1:]  # constant joint velocity, ends exactly at the target

    targets: list[np.ndarray] = [q_bottom] * int(round(cfg.warmup_s * cfg.fps))
    phases: list[str] = [PHASE_HOLD] * len(targets)
    strokes: list[int] = [-1] * len(targets)
    for k in range(cfg.n_strokes):
        for a, b, phase in ((q_bottom, q_top, PHASE_UP), (q_top, q_bottom, PHASE_DOWN)):
            targets += [a] * n_hold
            phases += [PHASE_HOLD] * n_hold
            strokes += [-1] * n_hold
            targets += [a + s * (b - a) for s in ramp]
            phases += [phase] * n_move
            strokes += [k] * n_move
    targets += [q_bottom] * n_hold
    phases += [PHASE_HOLD] * n_hold
    strokes += [-1] * n_hold
    return np.asarray(targets), phases, np.asarray(strokes)


def vertical_force_from_joints(tau_ext: np.ndarray, jac_z: np.ndarray) -> float:
    """Least-squares vertical TCP force (N) from shoulder_lift and elbow_flex tau_ext.

    Args:
        tau_ext: (2,) estimated external torque of shoulder_lift, elbow_flex in N*m.
        jac_z: (2,) d(TCP z)/dq of the same joints in m/rad.
    """
    jac_z = np.asarray(jac_z, dtype=float)
    return float(jac_z @ np.asarray(tau_ext, dtype=float) / (jac_z @ jac_z))


def summarize_strokes(frames: dict[str, np.ndarray], cfg: WeighRoutineConfig) -> list[dict[str, Any]]:
    """Mean of every feature over each up/down stroke, after dropping its first ``edge_s``.

    Args:
        frames: per-frame arrays with keys ``phase`` (str), ``stroke`` (int, -1 = hold)
            and every name in ``FEATURES``.

    Returns:
        One dict per stroke and direction: stroke, direction, n_frames, ``<feature>`` means (N).
    """
    edge = int(round(cfg.edge_s * cfg.fps))
    phase = np.asarray(frames["phase"])
    stroke = np.asarray(frames["stroke"])
    rows = []
    for k in sorted(set(stroke[stroke >= 0].tolist())):
        for direction in (PHASE_UP, PHASE_DOWN):
            idx = np.flatnonzero((stroke == k) & (phase == direction))[edge:]
            if len(idx) == 0:
                continue
            row: dict[str, Any] = {"stroke": int(k), "direction": direction, "n_frames": int(len(idx))}
            for f in FEATURES:
                row[f] = float(np.mean(np.asarray(frames[f])[idx]))
            rows.append(row)
    return rows


def run_means(strokes: list[dict[str, Any]]) -> dict[str, float]:
    """Average the stroke means per direction: keys ``<feature>_up`` / ``<feature>_down`` (N)."""
    out = {}
    for direction in (PHASE_UP, PHASE_DOWN):
        sel = [s for s in strokes if s["direction"] == direction]
        for f in FEATURES:
            out[f"{f}_{direction}"] = float(np.mean([s[f] for s in sel])) if sel else float("nan")
    return out


@dataclass
class Verdict:
    label: str  # HEAVIER | LIGHTER | UNSURE
    z_score: float  # (item - baseline mean) / baseline sd, in baseline standard deviations


def classify_against_baseline(item_delta: float, baseline_deltas: list[float], n_sigma: float = 2.0) -> Verdict:
    """Compare one loaded-minus-empty reading with repeated readings of the baseline item.

    Args:
        item_delta: the item's (loaded - empty) feature, N.
        baseline_deltas: the same quantity for >= 2 runs of the baseline item, N.
        n_sigma: half-width of the UNSURE band in baseline standard deviations.
    """
    if len(baseline_deltas) < 2:
        raise ValueError("Need at least 2 baseline runs to estimate their spread")
    mean = float(np.mean(baseline_deltas))
    sd = float(np.std(baseline_deltas, ddof=1))
    z = (item_delta - mean) / sd if sd > 0 else np.sign(item_delta - mean) * np.inf
    if abs(z) < n_sigma:
        return Verdict("UNSURE", float(z))
    return Verdict("HEAVIER" if z > 0 else "LIGHTER", float(z))


# Session label of the heavy reference item. With it, ``baseline`` is the light reference and an
# item is sorted by the midpoint between the two (``classify_two_references``).
HEAVY_REF_LABEL = "heavy_ref"


def pooled_sd(a: list[float], b: list[float]) -> float:
    """Pooled sample standard deviation of two groups (each >= 2 values)."""
    na, nb = len(a), len(b)
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    return float(np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)))


def classify_two_references(item_delta: float, light_deltas: list[float], heavy_deltas: list[float]) -> Verdict:
    """Sort one reading between a light and a heavy reference item: no UNSURE band.

    The threshold is the midpoint of the two reference means. ``z_score`` is the distance from that
    threshold in pooled reference standard deviations (sign = side, size = confidence).

    Args:
        item_delta: the item's (loaded - empty) feature, N.
        light_deltas: >= 2 runs of the light reference (session label ``baseline``), N.
        heavy_deltas: >= 2 runs of the heavy reference (session label ``heavy_ref``), N.
    """
    if len(light_deltas) < 2 or len(heavy_deltas) < 2:
        raise ValueError("Need at least 2 runs of each reference item to estimate their spread")
    light, heavy = float(np.mean(light_deltas)), float(np.mean(heavy_deltas))
    if heavy <= light:
        raise ValueError(
            f"Heavy reference mean {heavy:+.3f} N is not above the light reference mean {light:+.3f} N; "
            "the force does not separate them with this feature"
        )
    threshold = 0.5 * (light + heavy)
    sd = pooled_sd(light_deltas, heavy_deltas)
    z = (item_delta - threshold) / sd if sd > 0 else np.sign(item_delta - threshold) * np.inf
    return Verdict("HEAVIER" if item_delta > threshold else "LIGHTER", float(z))


def reference_separation(light_deltas: list[float], heavy_deltas: list[float]) -> dict[str, float]:
    """How well two references separate: means, midpoint threshold, pooled sd, and
    ``separation_sd`` = (heavy mean - light mean) / pooled sd (larger is easier to sort)."""
    light, heavy = float(np.mean(light_deltas)), float(np.mean(heavy_deltas))
    sd = pooled_sd(light_deltas, heavy_deltas)
    return {"light_mean": light, "heavy_mean": heavy, "threshold": 0.5 * (light + heavy), "pooled_sd": sd,
            "separation_sd": (heavy - light) / sd if sd > 0 else float("inf")}


@dataclass
class WeighReference:
    """Reference-item readings and the motion they were taken with (one weighing session).

    ``baseline_deltas`` alone: compare against one item with an UNSURE band. With
    ``heavy_deltas`` too, ``baseline`` is the light reference and items are sorted at the midpoint.
    """

    baseline_deltas: list[float]  # (loaded - empty) of the baseline (light) item, one per run, N
    routine: WeighRoutineConfig  # motion of those runs; later weighings must use the same
    pose_file: str  # weigh pose of those runs
    feature_key: str  # e.g. "delta_fz_slef_up"
    session_dir: str
    heavy_deltas: list[float] = field(default_factory=list)  # heavy reference runs (label heavy_ref), N

    @property
    def two_references(self) -> bool:
        return len(self.heavy_deltas) >= 2

    def classify(self, item_delta: float, n_sigma: float = 2.0) -> Verdict:
        """Midpoint between the two references when there are two, else baseline +- n_sigma."""
        if self.two_references:
            return classify_two_references(item_delta, self.baseline_deltas, self.heavy_deltas)
        return classify_against_baseline(item_delta, self.baseline_deltas, n_sigma)


def load_weigh_reference(session_dir: str | Path, feature: str = "fz_slef") -> WeighReference:
    """Read a ``scripts/hpi_weigh_routine.py`` session (``summary.csv`` + per-run ``config.json``).

    The motion settings come from the latest baseline run, so a weighing compared against these
    baselines repeats exactly the motion they were measured with.
    """
    import csv
    import json

    session = Path(session_dir)
    with open(session / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    key = f"delta_{feature}_{PHASE_UP}"
    baseline = [r for r in rows if r["label"] == "baseline" and r.get(key, "") != ""]
    if len(baseline) < 2:
        raise ValueError(
            f"{session}/summary.csv has {len(baseline)} baseline runs with {key}; need >= 2 "
            "(record an empty run, then the baseline item, in that session)"
        )
    heavy = [r for r in rows if r["label"] == HEAVY_REF_LABEL and r.get(key, "") != ""]
    if len(heavy) == 1:
        raise ValueError(f"{session}/summary.csv has 1 {HEAVY_REF_LABEL} run; need >= 2 (or none)")
    run_cfg = json.loads((session / baseline[-1]["run_id"] / "config.json").read_text())
    fields = WeighRoutineConfig.__dataclass_fields__
    routine = WeighRoutineConfig(**{k: v for k, v in run_cfg["routine"].items() if k in fields})
    return WeighReference(
        baseline_deltas=[float(r[key]) for r in baseline],
        routine=routine,
        pose_file=str(run_cfg["args"]["pose_file"]),
        feature_key=key,
        session_dir=str(session),
        heavy_deltas=[float(r[key]) for r in heavy],
    )


# ---------------------------------------------------------------------------
# Hardware runner
# ---------------------------------------------------------------------------


@dataclass
class WeighRunResult:
    frames: dict[str, np.ndarray] = field(default_factory=dict)
    strokes: list[dict[str, Any]] = field(default_factory=list)
    means: dict[str, float] = field(default_factory=dict)


class WeighRoutine:
    """Runs the fixed weighing motion on a connected SO follower and logs both force features.

    The observation pipeline must already contain the torque-estimator steps
    (``make_so_torque_pipeline_steps``) so that ``*.estimated/tau_ext`` and ``tcp/wrench/fz``
    are present after processing.
    """

    def __init__(self, robot: Any, observation_pipeline: Any, pin_ctx: Any, cfg: WeighRoutineConfig):
        self.robot = robot
        self.observation_pipeline = observation_pipeline
        self.pin_ctx = pin_ctx
        self.cfg = cfg
        self.motor_names = ARM_JOINTS + ["gripper"]
        # Called with every estimator-processed observation (e.g. to show the weighing in Rerun).
        self.observer: Any = None

    def read(self) -> dict[str, Any]:
        """One raw robot observation passed through the estimator pipeline."""
        observation = self.observation_pipeline(self.robot.get_observation())
        if self.observer is not None:
            self.observer(observation)
        return observation

    def current_positions(self) -> np.ndarray:
        obs = self.robot.get_observation()
        return np.array([obs[f"{m}.pos"] for m in self.motor_names], dtype=float)

    def _send(self, q_deg: np.ndarray) -> None:
        self.robot.send_action({f"{m}.pos": float(v) for m, v in zip(self.motor_names, q_deg, strict=True)})

    def move_to(
        self, q_target_deg: np.ndarray, start: dict[str, float] | None = None, gripper_immediate: bool = False
    ) -> None:
        """Linear joint-space move at ``approach_speed_deg_s`` (largest joint sets the duration).

        The gripper (0-100 range, not degrees) is limited by the same number per second, unless
        ``gripper_immediate`` commands it at its target from the first step. ``start`` defaults to
        the measured positions (see ``move_joints_linear``). The estimator is fed every step so it
        is converged when the strokes start.
        """
        from lerobot.robots.so_follower.leader_alignment import move_joints_linear

        target = {f"{m}.pos": float(v) for m, v in zip(self.motor_names, q_target_deg, strict=True)}
        move_joints_linear(
            self.robot, target, speed_per_s=self.cfg.approach_speed_deg_s, fps=self.cfg.fps, on_step=self.read,
            start=start, immediate=("gripper.pos",) if gripper_immediate else (),
        )

    def approach(
        self, q_target_deg: np.ndarray, start: dict[str, float] | None = None, gripper_immediate: bool = False
    ) -> None:
        """Move to the weigh pose with the elbow arriving from a larger angle (``approach_waypoints``).

        Use this, not :meth:`move_to`, for the move that ends where the strokes start, so every
        weighing (reference session, empty reference, object) leaves the still elbow in the same
        friction state. A second leg starts from the first leg's goal, not the measured pose.
        """
        begin = (
            np.array([float(start[f"{m}.pos"]) for m in self.motor_names])
            if start is not None
            else self.current_positions()
        )
        for q in approach_waypoints(begin, q_target_deg, self.cfg.elbow_approach_from_deg):
            self.move_to(q, start=start, gripper_immediate=gripper_immediate)
            start = {f"{m}.pos": float(v) for m, v in zip(self.motor_names, q, strict=True)}

    def run(self, q_bottom_deg: np.ndarray) -> WeighRunResult:
        """Execute warm-up + strokes from ``q_bottom_deg`` and return per-frame logs and stroke means.

        The gripper target stays at ``q_bottom_deg[5]`` for the whole run.
        """
        from lerobot.utils.robot_utils import precise_sleep

        q_bottom = np.asarray(q_bottom_deg, dtype=float)
        q_top = solve_stroke_top(q_bottom, self.cfg.stroke_height_m, self.pin_ctx, self.cfg)
        logger.info("Stroke: bottom %s -> top %s (deg, shoulder_lift / elbow_flex)",
                    np.round(q_bottom[1:3], 1).tolist(), np.round(q_top[1:3], 1).tolist())
        targets, phases, strokes = build_stroke_trajectory(q_bottom, q_top, self.cfg)

        idx_sl_ef = [ARM_JOINTS.index(j) for j in STROKE_JOINTS]
        log: dict[str, list] = {k: [] for k in (
            "t", "phase", "stroke", "fz", "fz_slef", "tau_sl", "tau_ef", "jz_sl", "jz_ef",
            "tcp_z", "gripper_current_raw",
            *[f"{m}.pos" for m in self.motor_names], *[f"{m}.target" for m in self.motor_names],
        )}
        t_start = time.perf_counter()
        for target, phase, stroke in zip(targets, phases, strokes, strict=True):
            t0 = time.perf_counter()
            self._send(target)
            obs = self.read()
            q = np.array([obs[f"{m}.pos"] for m in self.motor_names], dtype=float)
            pos, jac = tcp_jacobian_z(q, self.pin_ctx)
            jz = jac[2, idx_sl_ef]
            tau = np.array([obs[f"{j}.estimated/tau_ext"] for j in STROKE_JOINTS], dtype=float)
            log["t"].append(t0 - t_start)
            log["phase"].append(phase)
            log["stroke"].append(int(stroke))
            log["fz"].append(float(obs["tcp/wrench/fz"]))
            log["fz_slef"].append(vertical_force_from_joints(tau, jz))
            log["tau_sl"].append(tau[0])
            log["tau_ef"].append(tau[1])
            log["jz_sl"].append(jz[0])
            log["jz_ef"].append(jz[1])
            log["tcp_z"].append(pos[2])
            log["gripper_current_raw"].append(float(obs["gripper.current_raw"]))
            for i, m in enumerate(self.motor_names):
                log[f"{m}.pos"].append(q[i])
                log[f"{m}.target"].append(float(target[i]))
            precise_sleep(max(0.0, 1.0 / self.cfg.fps - (time.perf_counter() - t0)))

        frames = {k: np.asarray(v) for k, v in log.items()}
        stroke_rows = summarize_strokes(frames, self.cfg)
        return WeighRunResult(frames=frames, strokes=stroke_rows, means=run_means(stroke_rows))
