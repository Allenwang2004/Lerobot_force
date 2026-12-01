#!/usr/bin/env python
"""T2 — Offline weight-scale validation from synced replay datasets.

Recomputes τ_ext at four dynamics fidelity levels (L0 / L1 / L2 / L3) from raw
motor signals at the fixed fair-comparison configuration (30 Hz, 8/5/5 Hz
LPF), projects to TCP wrench via DLS, and estimates box mass from F_z / g.

The four levels form a complexity ladder — each addition is independently
measurable, so a reader can decide where the marginal accuracy gain stops
being worth the marginal complexity (ideal ordering: L0 > L1 > L2 > L3 error):

  L0 — gravity only                      ("TA-VLA" effective-dynamics baseline)
  L1 — + Coriolis + naive friction        (URDF-default Coulomb-viscous, GATED)
  L2 — + Coriolis + calibrated friction   (Stribeck, no-load calibration)
  L3 — + Coriolis + calibrated friction   (Stribeck, LOAD-CONDITIONED calibration)

L1 and L2 both pass through the same two-regime static/kinetic gate (E007) —
the only difference between them is calibration quality (URDF defaults vs.
fitted no-load Stribeck), not gate presence. This makes the L1→L2 step a clean
read on "does calibration help" rather than partly an artifact of L1 lacking
the standstill regime. L2→L3 isolates the marginal value of the load-dependent
fine-tuning calibration (E023) — the κ·N term that couples friction to the
carried mass.

Fair-comparison principle: the stored estimated/* / model/* / tcp/* / hpi/*
columns are NEVER read here. All signals are recomputed offline from raw motor
observations ({motor}.pos, .vel_hw, .current_raw, .load_raw).

Usage
-----
conda run -n lerobot python scripts/hpi_offline_weight_validation.py \\
    --robot_id my_arm_002 \\
    --dataset_root /home/ecappiell/datasets/hpi_experiment/hpi_boxes_ground_truth_replay_qs

Outputs (under --output_dir, default outputs/t2_weight_validation/)
-------
  per_frame.csv     — one row per (episode × level × frame)
  aggregated.csv    — one row per (episode × level), stats over the loaded window
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

# ── Experiment constants ──────────────────────────────────────────────────────

# True masses in grams (label → actual physical mass).
# Labels in task strings are rounded; true values are from the weigh-scale.
LABEL_TO_TRUE_MASS_G: dict[str, float] = {
    "0":   0.0,    # no-box zero-load control (E022 addendum) — exact, not weighed
    "1":   1.0,
    "50":  48.1,
    "100": 101.6,
    "200": 202.9,
}

# Timing for the box-held window in the quasi-static replay trajectory
# (seconds; corrected per E021/E023 — the box is picked up at ~11 s and placed
# back down at ~55 s, NOT the [8.5, 44.0] window from the original faster
# trajectory — using the old window would label ~75 frames/episode "loaded"
# while the gripper was actually empty, inflating both T2 and calibration error).
BOX_PICKED_UP_S  = 11.0  # arm fully loaded from this timestamp
BOX_PLACED_DOWN_S = 55.0  # box first contacts table

G_MS2 = 9.81  # m/s²

# URDF-default friction parameters used for L1's *naive* kinetic model
# (uniform across all joints — no per-joint calibration, no Stribeck shape,
# no load coupling: this is intentionally the simplest possible model).
URDF_VISCOUS_B  = 0.60   # N·m·s/rad
URDF_COULOMB_FC = 0.052  # N·m
URDF_EPSILON    = 0.05   # rad/s (tanh smoothing threshold)

# L3 reads the load-conditioned fine-tuning calibration produced by E023
# (`scripts/hpi_load_dependent_calibration.py`). Default location mirrors that
# script's `--output_dir` default.
DEFAULT_LOAD_DEPENDENT_CALIBRATION_DIR = "outputs/load_dependent_calibration"

# Wrench index in LOCAL_WORLD_ALIGNED Pinocchio frame:
#   [fx, fy, fz, tx, ty, tz]  — fz is the vertical axis (opposed by weight)
WRENCH_FZ_IDX = 2


# ── Label parsing ─────────────────────────────────────────────────────────────

def _parse_label(task_str: str) -> str | None:
    """Extract the numeric weight label from e.g. 'Pick weight w:50g replay'."""
    m = re.search(r"w:(\d+)g", task_str)
    return m.group(1) if m else None


def _true_mass_g(label: str) -> float:
    if label not in LABEL_TO_TRUE_MASS_G:
        raise ValueError(
            f"Unknown label {label!r}. Known: {list(LABEL_TO_TRUE_MASS_G)}"
        )
    return LABEL_TO_TRUE_MASS_G[label]


# ── Static/kinetic friction blend (mirrors compute_B_with_static, E007) ──────

def _blend_static_kinetic(
    dq: np.ndarray,
    balance_demand: np.ndarray,
    tau_kinetic: np.ndarray,
    tau_s_break: np.ndarray,
    epsilon: np.ndarray | float,
) -> np.ndarray:
    """Smoothly blend static (at-rest) and kinetic (sliding) friction regimes.

    Exact port of `SymbolicDynamicsCompiler.compute_B_with_static` /
    `compute_B_static` (see `dynamics/symbolic_dynamics.py`) — duplicated here
    (rather than imported) so L1 can run the *same gate mechanism* with
    URDF-default parameters instead of calibrated ones, and L3 can run it with
    the load-conditioned calibration. This is the piece that was missing from
    L1: without it, `tanh(dq/ε) → 0` at standstill reports zero friction and
    the static balance demand leaks straight into τ_ext as phantom load.

      α(|dq|) = tanh(|dq| / ω)²,  ω = min(2ε, 0.1 rad/s)   — 0 at rest, 1 moving
      τ_static  = τ_s_break · tanh(ρ / τ_s_break)           — saturating absorber
      τ_f       = (1 − α)·τ_static + α·τ_kinetic
    """
    dq = np.asarray(dq, dtype=float)
    balance_demand = np.asarray(balance_demand, dtype=float)
    tau_s_break = np.maximum(np.asarray(tau_s_break, dtype=float), 1e-6)
    omega_trans = np.minimum(np.maximum(np.asarray(epsilon, dtype=float), 1e-6) * 2.0, 0.1)

    alpha = np.tanh(np.abs(dq) / omega_trans) ** 2
    tau_static = tau_s_break * np.tanh(balance_demand / tau_s_break)
    return (1.0 - alpha) * tau_static + alpha * tau_kinetic


# ── Level-specific τ_ext ─────────────────────────────────────────────────────

def _level_tau_ext(
    out: dict[str, np.ndarray],
    vel_rad: np.ndarray,
    level: str,
    *,
    l3_params: dict[str, np.ndarray] | None = None,
    load_proxy_n: np.ndarray | None = None,
) -> np.ndarray:
    """Derive level-specific τ_ext from RecomputeContext step output.

    All levels share the same filtered velocity, tau_motor, tau_gravity, and
    tau_coriolis (LPF at 8/5/5 Hz). They differ only in how much friction is
    subtracted — this is the complexity ladder (ideal: L0 > L1 > L2 > L3 error):
      L0 — gravity only                     (TA-VLA effective-dynamics baseline)
      L1 — + Coriolis + naive friction       (URDF-default Coulomb-viscous, GATED)
      L2 — + Coriolis + calibrated friction  (Stribeck, no-load calibration, GATED)
      L3 — + Coriolis + calibrated friction  (Stribeck, load-conditioned calib., GATED)

    L1 and L2 both pass through the static/kinetic gate (`_blend_static_kinetic`,
    a.k.a. Module B+A / E007) — they differ ONLY in calibration quality (raw
    URDF defaults vs. fitted no-load Stribeck), not in gate presence, so the
    L1→L2 jump is a clean read on "does calibration help" rather than partly an
    artifact of L1 lacking the standstill regime.

    L3 additionally couples friction to the carried load via κ·N·tanh(dq/ε)
    (E023's load-dependent fine-tuning calibration). N must NOT be |τ_load|
    from the true mass — at evaluation time the mass is exactly what we are
    trying to estimate (only the *calibration* procedure gets to see ground
    truth). `load_proxy_n` is a mass-blind, real-time-realizable stand-in for
    that signal; `main` selects which one to pass via `--l3_load_proxy`
    (see its help text for the full writeup). Two candidates were tried, and
    BOTH are structurally mismatched with what κ was calibrated against
    (the calibration's clean |τ_load|, which is exactly 0 with no load and
    scales linearly with mass thereafter):

      • kinematic  (default, `load_proxy_n=None` → falls back here to
        N = M·d²q + C·dq + G, what `compute_B_load_dep` uses live): tracks
        true load poorly — range ~0.0009-0.0046 Nm across load levels, ~50-100x
        smaller than the true |τ_load| signal's range, because it's dominated
        by the replay trajectory's kinematics (near-identical at every
        payload). κ·N stays a small, roughly load-independent perturbation —
        "doing little" rather than "doing harm".

      • tau_ext_lag (the *previous* frame's |τ_ext| — one frame of causal lag
        breaks the τ_ext↔τ_friction circularity): tracks true load FAR better
        (range ~0.08-0.62 Nm, corr 0.74-0.98 with true mass) — confirming the
        intuition that τ_ext carries most of the load-relevant variance — BUT
        carries a large load-INDEPENDENT "floor" (model/calibration residual
        present even at zero load, e.g. ≈0.26 Nm for shoulder_lift at 0g) that
        |τ_load| never has. Feeding this into κ·N injects a roughly-constant
        spurious "phantom load" correction that κ never anticipated, and which
        is *largest* at low loads — exactly backwards (spurious ≈0.095 Nm at
        0g vs. ≈0.021 Nm at 200g, where the true signal has grown enough to
        dominate the floor). Net effect: uniformly WORSE bias than the
        kinematic proxy at every load level.

    Conclusion: there is no naturally-available real-time proxy that
    reproduces the shape of the signal κ was fit against — this is a genuine
    calibration↔deployment identifiability gap, not a bug. The kinematic
    proxy ships as the default because it empirically does the least harm;
    `tau_ext_lag` remains available via `--l3_load_proxy` purely as a
    documented ablation (see E024).

    The inertial term (M·d²q/dt²) is intentionally excluded from all levels so
    the comparison is purely about friction-model fidelity, not FD noise.
    For L2: tau_ext_L2 = tau_motor - G - C - B_calib
                       = result.tau_ext + result.tau_inertial
    """
    tau_motor    = np.asarray(out["tau_motor"])
    tau_gravity  = np.asarray(out["tau_gravity"])
    tau_coriolis = np.asarray(out["tau_coriolis"])
    tau_friction = np.asarray(out["tau_friction"])  # calibrated Stribeck from LPF
    tau_inertial = np.asarray(out["tau_inertial"])  # M·ddq_fd (excluded from all levels)

    if level == "L0":
        return tau_motor - tau_gravity

    # ρ = τ_motor − G − C·dq̇ − M·d²q : net torque friction must supply to hold
    # equilibrium (computed BEFORE subtracting friction, to avoid circularity).
    # Needed by the static-equilibrium gate for L1 and L3.
    balance_demand = tau_motor - tau_gravity - tau_coriolis - tau_inertial

    if level == "L1":
        tau_kinetic = (URDF_VISCOUS_B * vel_rad
                       + URDF_COULOMB_FC * np.tanh(vel_rad / URDF_EPSILON))
        # Same fallback the production estimator uses when uncalibrated
        # (`lpf_state_estimator.py`): breakaway ≈ 2× Coulomb, conservative.
        tau_s_break = np.full_like(tau_kinetic, URDF_COULOMB_FC * 2.0)
        B_naive = _blend_static_kinetic(vel_rad, balance_demand, tau_kinetic, tau_s_break, URDF_EPSILON)
        return tau_motor - tau_gravity - tau_coriolis - B_naive

    if level == "L2":
        # result.tau_ext already subtracted inertial; add it back to exclude it
        return tau_motor - tau_gravity - tau_coriolis - tau_friction

    if level == "L3":
        if l3_params is None:
            raise ValueError("L3 requires load-dependent calibration params (l3_params)")

        # Causal |τ_ext|-lag proxy (preferred — see docstring) if supplied,
        # else the kinematic proxy N = M·d²q + C·dq + G (`lpf_state_estimator`'s
        # live default — empirically near load-blind on this trajectory).
        N = load_proxy_n if load_proxy_n is not None else (tau_inertial + tau_coriolis + tau_gravity)

        eps = np.maximum(l3_params["epsilon"], 1e-6)
        tanh_term = np.tanh(vel_rad / eps)
        stribeck_scale = l3_params["coulomb_Fc"] + (l3_params["stribeck_Fs"] - l3_params["coulomb_Fc"]) * np.exp(
            -((np.abs(vel_rad) / np.maximum(l3_params["stribeck_vs"], 1e-6)) ** l3_params["delta"])
        )
        tau_kinetic = (
            l3_params["viscous_B"] * vel_rad
            + stribeck_scale * tanh_term
            + l3_params["kappa"] * np.abs(N) * tanh_term
        )
        tau_s_break = np.maximum(l3_params["coulomb_Fc"] + l3_params["stribeck_Fs"], 1e-6)
        B_load_dep = _blend_static_kinetic(vel_rad, balance_demand, tau_kinetic, tau_s_break, l3_params["epsilon"])
        return tau_motor - tau_gravity - tau_coriolis - B_load_dep

    raise ValueError(f"Unknown level {level!r}. Expected one of 'L0', 'L1', 'L2', 'L3'.")


# ── L3 calibration loading ───────────────────────────────────────────────────

def _load_l3_friction_params(path: Path, motor_names: list[str]) -> dict[str, np.ndarray]:
    """Load per-motor load-conditioned friction params from the E023 JSON.

    The payload (written directly by `hpi_load_dependent_calibration.py`, NOT
    via `save_dynamics_calibration_payload`) keys motors at the top level:
        payload[motor]["models"][payload[motor]["selected_model"]] = {...}
    Returns arrays in `motor_names` order, ready for vectorized use in
    `_level_tau_ext`.
    """
    payload = json.loads(path.read_text())
    fields = ["viscous_B", "coulomb_Fc", "epsilon", "stribeck_Fs", "stribeck_vs", "kappa", "delta"]
    collected: dict[str, list[float]] = {f: [] for f in fields}
    for motor in motor_names:
        entry = payload.get(motor, {})
        if not entry:
            raise KeyError(f"Load-dependent calibration {path} has no entry for motor {motor!r}")
        model_name = entry.get("selected_model") or payload.get("selected_model") or "stribeck_load_dep"
        params = entry.get("models", {}).get(model_name) or entry.get("prior") or {}
        for f in fields:
            collected[f].append(float(params[f]))
    return {f: np.asarray(v, dtype=float) for f, v in collected.items()}


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_id",         default="my_arm_002")
    parser.add_argument("--robot_type",       default="so101_follower")
    parser.add_argument("--dataset_root",
        required=True)
    parser.add_argument("--dataset_repo_id",
        required=True)
    parser.add_argument("--output_dir",       default="outputs/t2_weight_validation")
    parser.add_argument("--levels",           nargs="+", default=["L0", "L1", "L2", "L3"],
        help="Complexity ladder to evaluate: L0=gravity-only (TA-VLA baseline), "
             "L1=naive gated friction (URDF defaults), L2=calibrated friction "
             "(no-load), L3=calibrated friction (load-conditioned, E023). "
             "Ideal ordering: L0 > L1 > L2 > L3 abs-error.")
    parser.add_argument("--load_dependent_calibration_json", default=None,
        help="Path to the E023 load-dependent calibration JSON consumed by L3. "
             f"Default: {DEFAULT_LOAD_DEPENDENT_CALIBRATION_DIR}/<robot_id>_dynamics_load_dependent.json "
             "(only required if 'L3' is in --levels).")
    parser.add_argument("--l3_load_proxy", default="kinematic", choices=["kinematic", "tau_ext_lag"],
        help="Real-time, mass-blind load proxy N fed to L3's κ·N·tanh(·) term "
             "(the calibration itself always uses the ground-truth |τ_load|; this "
             "flag only controls what a deployed model would see at inference time). "
             "'kinematic' (default) = N = M·d²q + C·dq + G — empirically load-blind on "
             "this quasi-static trajectory (range ~50-100x smaller than the true load "
             "signal) but at least close to zero, so κ·N stays a small perturbation. "
             "'tau_ext_lag' = N = |τ_ext| from the PREVIOUS frame (one-frame causal lag "
             "to break the τ_ext↔τ_friction circularity) — tracks true load far better "
             "(corr. 0.74-0.98) but carries a large load-INDEPENDENT 'floor' (model/"
             "calibration residual, e.g. ≈0.26 Nm for shoulder_lift even at 0g) that the "
             "calibration's clean |τ_load| signal never had (it is exactly 0 with no "
             "load). κ was fit against that zero-floored signal, so feeding it a "
             "floored proxy injects a roughly-constant spurious 'phantom load' "
             "correction — empirically WORSE on every metric, and worst at low loads "
             "(spurious ≈0.095 Nm at 0g vs. ≈0.021 Nm at 200g, i.e. backwards-weighted "
             "relative to where correction is actually needed). Kept here as an "
             "ablation/comparison option, not because it performs better.")
    parser.add_argument("--show_progress",    action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Imports ───────────────────────────────────────────────────────────────
    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import (
        MOTOR_NAMES,
        build_recompute_context,
        iter_episode_frames,
        recompute_tcp_wrench,
    )

    # ── L3: load the load-conditioned fine-tuning calibration (E023) ─────────
    l3_params: dict[str, np.ndarray] | None = None
    if "L3" in args.levels:
        l3_json_path = (
            Path(args.load_dependent_calibration_json)
            if args.load_dependent_calibration_json
            else Path(DEFAULT_LOAD_DEPENDENT_CALIBRATION_DIR) / f"{args.robot_id}_dynamics_load_dependent.json"
        )
        if not l3_json_path.is_file():
            raise FileNotFoundError(
                f"L3 requires the load-dependent calibration JSON; not found at {l3_json_path}. "
                "Run scripts/hpi_load_dependent_calibration.py first (E023), or pass "
                "--load_dependent_calibration_json explicitly, or drop 'L3' from --levels."
            )
        print(f"Loading L3 load-conditioned calibration: {l3_json_path}")
        l3_params = _load_l3_friction_params(l3_json_path, MOTOR_NAMES)

    # ── Load dataset ──────────────────────────────────────────────────────────
    print(f"Loading dataset …")
    ds = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    names = list(ds.meta.names["observation.state"])
    idx_map = {n: i for i, n in enumerate(names)}
    print(f"  {ds.num_episodes} episodes  ·  {ds.num_frames} total frames  ·  {ds.fps} Hz")

    # ── Build shared recompute context ────────────────────────────────────────
    print("Building recompute context (LPF 8/5/5 Hz) …")
    ctx = build_recompute_context(
        robot_id=args.robot_id,
        robot_type=args.robot_type,
        sample_hz=30.0,
        velocity_filter_cutoff_hz=8.0,
        current_filter_cutoff_hz=5.0,
        acceleration_filter_cutoff_hz=5.0,
    )
    print("  Ready.")

    # ── Open output files ─────────────────────────────────────────────────────
    pf_path  = out_dir / "per_frame.csv"
    agg_path = out_dir / "aggregated.csv"

    pf_fields = [
        "episode_index", "box_label", "true_mass_g",
        "frame_rel", "timestamp_s", "in_loaded_window",
        "level",
        "tau_ext_shoulder_pan", "tau_ext_shoulder_lift", "tau_ext_elbow_flex",
        "tau_ext_wrist_flex",   "tau_ext_wrist_roll",   "tau_ext_gripper",
        "wrench_fx_N", "wrench_fy_N", "wrench_fz_N",
        "wrench_tx_Nm", "wrench_ty_Nm", "wrench_tz_Nm",
        "m_est_g",
    ]
    agg_fields = [
        "episode_index", "box_label", "true_mass_g", "level",
        "n_loaded_frames",
        "m_est_median_g", "m_est_mean_g", "m_est_std_g",
        "abs_err_median_g", "abs_err_mean_g",
        "signed_err_median_g", "signed_err_mean_g",
    ]

    agg_rows: list[dict] = []

    with open(pf_path, "w", newline="") as pf_fh:
        pf_writer = csv.DictWriter(pf_fh, fieldnames=pf_fields)
        pf_writer.writeheader()

        for ep_idx in range(ds.num_episodes):
            # ── Identify box ──────────────────────────────────────────────────
            ep_row   = ds.meta.episodes[ep_idx]
            tasks    = ep_row.get("tasks", [])
            task_str = tasks[0] if tasks else ""
            label     = _parse_label(task_str)
            if label is None:
                print(f"  Skipping ep {ep_idx}: cannot parse label from {task_str!r}")
                continue
            true_mass = _true_mass_g(label)

            print(f"\n── Episode {ep_idx}  label=w:{label}g  "
                  f"true_mass={true_mass} g  ──────────────────")

            # ── Iterate frames sequentially (feeds LPF state) ──────────────
            ctx.reset()
            m_est_per_level: dict[str, list[float]] = {lv: [] for lv in args.levels}
            # Causal load-proxy state for L3, only used when
            # --l3_load_proxy=tau_ext_lag: previous frame's |τ_ext| (one frame
            # of lag at 30 Hz breaks the τ_ext ↔ τ_friction circularity).
            # NOTE: empirically this proxy makes L3 WORSE — see the
            # --l3_load_proxy help text and E024 for the "spurious floor"
            # finding (|τ_ext| carries a load-independent residual that the
            # calibration's zero-floored |τ_load| training signal never had).
            # Kept only as an explicit ablation path; the shipped default
            # ("kinematic") falls back to N = M·d²q + C·dq + G inside
            # `_level_tau_ext` (passed as `load_proxy_n=None`).
            prev_abs_tau_ext: np.ndarray | None = None

            frame_iter = iter_episode_frames(ds, ep_idx)
            if args.show_progress:
                from tqdm.auto import tqdm
                n_frames = int(ds.meta.episodes[ep_idx]["length"])
                frame_iter = tqdm(frame_iter, total=n_frames, desc=f"ep {ep_idx}")

            for rel_i, frame in frame_iter:
                ts = float(frame.get("timestamp", np.array(rel_i / ds.fps)))
                in_window = bool(BOX_PICKED_UP_S <= ts <= BOX_PLACED_DOWN_S)

                # q_rad for Jacobian — extracted from raw pos (degrees → radians)
                state = np.asarray(frame["observation.state"])
                q_rad = np.deg2rad([state[idx_map[f"{m}.pos"]] for m in MOTOR_NAMES])

                # Run LPF step — internally filters at 8/5/5 Hz
                out = ctx.step(frame, names, t=ts)
                vel_rad = np.asarray(out["vel_rad"])

                for level in args.levels:
                    load_proxy_n = prev_abs_tau_ext if args.l3_load_proxy == "tau_ext_lag" else None
                    tau_ext = _level_tau_ext(
                        out, vel_rad, level,
                        l3_params=l3_params,
                        load_proxy_n=load_proxy_n,
                    )
                    wrench  = recompute_tcp_wrench(tau_ext, q_rad, pin_ctx=ctx.pin_ctx)
                    fz      = float(wrench[WRENCH_FZ_IDX])
                    m_est   = fz / G_MS2 * 1000.0  # convert kg → g

                    pf_writer.writerow({
                        "episode_index":        ep_idx,
                        "box_label":            f"w:{label}g",
                        "true_mass_g":          true_mass,
                        "frame_rel":            rel_i,
                        "timestamp_s":          round(ts, 4),
                        "in_loaded_window":     int(in_window),
                        "level":                level,
                        "tau_ext_shoulder_pan": round(float(tau_ext[0]), 6),
                        "tau_ext_shoulder_lift":round(float(tau_ext[1]), 6),
                        "tau_ext_elbow_flex":   round(float(tau_ext[2]), 6),
                        "tau_ext_wrist_flex":   round(float(tau_ext[3]), 6),
                        "tau_ext_wrist_roll":   round(float(tau_ext[4]), 6),
                        "tau_ext_gripper":      round(float(tau_ext[5]), 6),
                        "wrench_fx_N":          round(float(wrench[0]), 6),
                        "wrench_fy_N":          round(float(wrench[1]), 6),
                        "wrench_fz_N":          round(fz, 6),
                        "wrench_tx_Nm":         round(float(wrench[3]), 6),
                        "wrench_ty_Nm":         round(float(wrench[4]), 6),
                        "wrench_tz_Nm":         round(float(wrench[5]), 6),
                        "m_est_g":              round(m_est, 4),
                    })

                    if in_window:
                        m_est_per_level[level].append(m_est)

                # Update the causal load-proxy state for the *next* frame's L3
                # using `out["tau_ext"]` — RecomputeContext's canonical
                # friction-subtracted residual (= L2's τ_ext, the live
                # production wrench-estimation signal). One-frame lag avoids
                # the τ_ext ↔ τ_friction circularity (see docstring).
                prev_abs_tau_ext = np.abs(np.asarray(out["tau_ext"]))

            # ── Aggregate over loaded window ───────────────────────────────
            for level in args.levels:
                vals = np.array(m_est_per_level[level])
                if len(vals) == 0:
                    print(f"  Warning: no loaded-window frames found for ep {ep_idx} {level}")
                    continue
                abs_errs    = np.abs(vals - true_mass)
                signed_errs = vals - true_mass
                row = {
                    "episode_index":       ep_idx,
                    "box_label":           f"w:{label}g",
                    "true_mass_g":         true_mass,
                    "level":               level,
                    "n_loaded_frames":     len(vals),
                    "m_est_median_g":      round(float(np.median(vals)),     4),
                    "m_est_mean_g":        round(float(np.mean(vals)),       4),
                    "m_est_std_g":         round(float(np.std(vals)),        4),
                    "abs_err_median_g":    round(float(np.median(abs_errs)), 4),
                    "abs_err_mean_g":      round(float(np.mean(abs_errs)),   4),
                    "signed_err_median_g": round(float(np.median(signed_errs)), 4),
                    "signed_err_mean_g":   round(float(np.mean(signed_errs)),   4),
                }
                agg_rows.append(row)
                print(f"  {level}  n={len(vals):4d}  "
                      f"m_est_med={np.median(vals):7.2f} g  "
                      f"abs_err_med={np.median(abs_errs):7.2f} g  "
                      f"(true={true_mass} g)")

    # ── Write aggregated CSV ──────────────────────────────────────────────────
    with open(agg_path, "w", newline="") as agg_fh:
        writer = csv.DictWriter(agg_fh, fieldnames=agg_fields)
        writer.writeheader()
        writer.writerows(agg_rows)

    sz_pf  = pf_path.stat().st_size  // 1024
    sz_agg = agg_path.stat().st_size // 1024
    print(f"\n✅  Per-frame CSV  : {pf_path}  ({sz_pf} KB)")
    print(f"✅  Aggregated CSV : {agg_path}  ({sz_agg} KB)")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n── Summary ─────────────────────────────────────────────────────────")
    print(f"{'Box':>8}  {'True(g)':>7}  {'Level':>4}  "
          f"{'m_med(g)':>9}  {'abs_err_med(g)':>14}  {'n':>6}")
    print("─" * 62)
    for r in agg_rows:
        print(f"{r['box_label']:>8}  {r['true_mass_g']:>7.1f}  {r['level']:>4}  "
              f"{r['m_est_median_g']:>9.2f}  {r['abs_err_median_g']:>14.2f}  "
              f"{r['n_loaded_frames']:>6}")

    # ── Sanity check: complexity-ladder ordering on heavy boxes ──────────────
    # Each level adds one piece of fidelity over the previous one — ideal
    # ordering is a monotone error decrease L0 ≥ L1 ≥ L2 ≥ L3, so the marginal
    # value of every addition (gating, calibration, load-conditioning) is
    # independently visible and a reader can decide where to stop.
    print("\n── Sanity checks ───────────────────────────────────────────────────")
    agg_by = {(r["box_label"], r["level"]): r for r in agg_rows}
    ladder = [lv for lv in ["L0", "L1", "L2", "L3"] if lv in args.levels]
    for label_str in [f"w:{l}g" for l in ["100", "200"]]:
        errs = {lv: agg_by.get((label_str, lv), {}).get("abs_err_median_g", None) for lv in ladder}
        if all(v is not None for v in errs.values()):
            ok = all(errs[ladder[i]] >= errs[ladder[i + 1]] for i in range(len(ladder) - 1))
            flag = "✅" if ok else "⚠️ "
            chain = " ≥ ".join(f"{lv}={errs[lv]:.2f}" for lv in ladder)
            print(f"  {flag} {label_str}  {chain} g  ({' ≥ '.join(ladder)}: {ok})")
        else:
            print(f"  ⚠️  {label_str}: missing level data")

    # 1g should be near noise floor (< 10 g) at all levels
    for lv in args.levels:
        r = agg_by.get(("w:1g", lv))
        if r:
            ok = r["abs_err_median_g"] < 10.0
            print(f"  {'✅' if ok else '⚠️ '} w:1g {lv}  abs_err_med={r['abs_err_median_g']:.2f} g  "
                  f"(noise floor check < 10 g: {ok})")


if __name__ == "__main__":
    main()
