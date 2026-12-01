#!/usr/bin/env python
"""E021 — Load-dependent friction calibration: joint Stribeck+load fit across
the 5 ground-truth weight-replay episodes (0g no-box control / 1g / 50g / 100g / 200g).

Why this script exists
----------------------
The existing calibration (`lerobot-calibrate-so-dynamics`, fitted in
`calibration.py::_fit_model_b`) sweeps each joint **unloaded** at several
speeds and fits a Stribeck model with a load term
``kappa * |N| * tanh(dq/eps)``. Because the sweep never varies the load, the
data cannot identify ``kappa`` — it comes out ≈0 (see E006: "κ ≈ 0 from
unloaded calibration underestimates friction under load"). The resulting L2
calibration is therefore informative for the low-load joints (gripper,
shoulder_pan, wrist_roll) but not for the joints that are actually loaded
during box-carrying (shoulder_lift, wrist_flex, elbow_flex) — exactly the
limitation flagged in E006/E009 and the planning note in E021.

This script instead fits the **same** Stribeck+load parametrisation but pools
data **across the 5 known box masses** (0 / 1 / 50 / 100 / 200 g, recorded as
synced replays of one quasi-static master trajectory — see
`hpi_boxes_ground_truth_replay_qs` / E021-E022). The ``0g`` run is a true
no-box, zero-load **control**: even the lightest 1g box still perturbs the
gripper/finger contact readings relative to an empty gripper, so it doesn't
make a clean ``N=0`` anchor on its own — the dedicated 0g replay gives the
fit a genuine zero-load reference point. With ``N`` now spanning exactly zero
up through ~200x the lightest nonzero load, ``kappa`` becomes properly
identified — producing a genuinely *load-dependent* L2 calibration, which is
the contribution the paper claims.

Physics (quasi-static / ddq≈0 assumption — see E021 item 1)
------------------------------------------------------------
Per joint, the rigid-body EOM is::

    tau_motor = M(q) qdd + C(q, qd) qd + G(q) + tau_friction + tau_load

Under quasi-static motion (qdd ≈ 0, the entire point of re-recording slowly)
the inertial term M·qdd vanishes, so the frictional torque to be fit is the
residual::

    tau_friction = tau_motor - tau_gravity - tau_coriolis - tau_load

``tau_motor``/``tau_gravity``/``tau_coriolis`` come straight out of the same
``RecomputeContext``/LPF pipeline used everywhere else in this experiment
(8/5/5 Hz, fair-comparison principle — see `hpi_offline_weight_validation.py`).
``tau_load`` — the joint-space torque contribution of the **known** carried
mass — is the forward Jacobian-transpose map of a vertical gravitational
force at the TCP:

    tau_load(q) = J(q)^T @ [0, 0, -m·g, 0, 0, 0]

(the mirror image of `recompute_tcp_wrench`'s damped-least-squares *inverse*
map, which goes wrench → tau_ext; here mass is known so we go the other way,
tau_load → and use its magnitude as the load proxy ``N`` for that joint).

The load proxy ``N`` is intentionally ``|tau_load|`` alone (the box's contribution
only), NOT ``N_arm + |tau_load|``. This is the correct formulation for the
complementary "incremental" fitting approach: the six baseline Stribeck shape
parameters already capture friction at the nominal (no-load) arm configuration
via the L2 prior. Kappa specifically models the EXTRA friction per unit of EXTRA
load (the box). Adding N_arm to N_proxy would make kappa absorb both
configuration-dependent friction variation (G(q) varies heavily frame-to-frame
as the arm sweeps through different poses) and load-dependent variation — causing
it to double-count configuration effects already baked into the L2 prior, and
empirically producing worse kappa estimates and substantially worse L3 bias
correction (validated in E024: v3 run with N = N_arm + |tau_load| gave 0g bias
of −27g vs −2g with N = |tau_load| alone, and lost the 200g bias reduction).

The fit per joint pools ``(dq, N=|tau_load|, target=tau_friction)`` triples
from all 5 episodes and solves the same residual form as `_fit_model_b`::

    pred = viscous_B*dq
         + stribeck_scale(dq) * tanh(dq/eps)
         + kappa * N * tanh(dq/eps)

    stribeck_scale(dq) = coulomb_Fc + (stribeck_Fs - coulomb_Fc)
                                      * exp(-(|dq|/stribeck_vs)^delta)

Complementary, not from-scratch (the point is `kappa`)
-------------------------------------------------------
This is **not** meant to replace `calibrate_so_dynamics` — that dedicated sweep
(several speeds, purpose-built segments) already identifies the six "shape"
params well; ~30s of pooled carry-window data per load level is far too little
to out-do it on those. What that sweep *cannot* do is identify ``kappa``,
because an unloaded sweep never varies ``N`` (E006: "kappa ~= 0 from unloaded
calibration underestimates friction under load").

So `_fit_load_dependent_stribeck` loads the established calibration via
`friction_calibration.resolve_friction_parameters` as a **prior**: the six
shape params start there and are only *fine-tuned* — pulled back toward the
prior by a ridge term (``--regularization_weight``, default 10) — while
``kappa`` starts near-but-not-at its (structurally unidentifiable, ~0) prior,
is **not** regularised toward it, and gets a wide bound (``--kappa_max``,
default 200 — the old single-condition fit was saturating several joints
against the previous bound of 50). Net effect: this script answers exactly one
question the no-load calibration structurally cannot — "how much does friction
actually grow with load?" — while inheriting everything else.

Output
------
Writes a calibration JSON in the same schema as
`friction_calibration.py::save_dynamics_calibration_payload` (model
``stribeck_load_dep``, alias ``model_c``/``stribeck``), to a **separate** file
(``--output``, default ``<robot_id>_dynamics_load_dependent.json``) so the
existing single-condition calibration remains available as the comparison
baseline (E021 item 4 — "keep the old ... only as a comparison baseline").

Usage
-----
conda run -n lerobot python scripts/hpi_load_dependent_calibration.py \\
    --robot_id my_arm_002 \\
    --dataset_root ~/datasets/hpi_experiment/hpi_boxes_ground_truth_replay_qs \\
    --dataset_repo_id ecappiell/hpi_boxes_ground_truth_replay_qs \\
    --show_progress

Outputs (under --output_dir, default outputs/load_dependent_calibration/)
-------
  per_joint_fit.csv        — one row per joint: fitted params + RMSE/MAE/R^2
  per_frame_samples.csv    — pooled (episode, joint, dq, N, target) samples used in the fit
  <robot_id>_dynamics_load_dependent.json — calibration payload (stribeck_load_dep)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ── Experiment constants (mirrors hpi_offline_weight_validation.py) ──────────

LABEL_TO_TRUE_MASS_G: dict[str, float] = {
    "0": 0.0,  # no-box zero-load control (E022 addendum) — exact, not weighed
    "1": 1.0,
    "50": 48.1,
    "100": 101.6,
    "200": 202.9,
}

# Box-held window for the new quasi-static replay master (corrected on-the-day,
# from direct observation of the recording): the box is picked up at ~t=11s and
# placed back down at ~t=55s — outside [11, 55] the gripper is empty regardless
# of which weight-level episode this is. The *previous* E006-derived defaults
# ([8.5, 44.0], for the original *faster* trajectory) started ~2.5s **before**
# pickup — so ~75 frames/episode were being treated as "loaded" (a known-mass
# `tau_load` was computed and subtracted from the residual) while the gripper
# was actually empty, injecting a bogus load term into `target_friction` and
# inflating the fit error. Re-check against this recording's banner/plot and
# override via --window if these drift.
BOX_PICKED_UP_S = 11.0
BOX_PLACED_DOWN_S = 55.0

G_MS2 = 9.81
WRENCH_FZ_IDX = 2  # [fx, fy, fz, tx, ty, tz] in LOCAL_WORLD_ALIGNED — fz is vertical

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def _parse_label(task_str: str) -> str:
    m = re.search(r"w:(\d+)g", task_str)
    if not m:
        raise ValueError(f"Could not parse weight label (w:<N>g) from task string: {task_str!r}")
    return m.group(1)


def _load_induced_joint_torque(pin_ctx, q_rad: np.ndarray, mass_kg: float) -> np.ndarray:
    """tau_load(q) = J(q)^T @ [0, 0, -m*g, 0, 0, 0] — forward map of a known
    vertical TCP load into joint-space torque (N·m), per joint, 6-vector.

    This is the mirror of `recompute_tcp_wrench` (which solves the *inverse*
    problem tau_ext -> wrench via damped least squares): here the load is
    known exactly (weigh-scale mass), so the forward Jacobian-transpose map is
    exact — no DLS regularisation needed.
    """
    import pinocchio as pin

    pin.computeJointJacobians(pin_ctx.model, pin_ctx.data, np.asarray(q_rad))
    J = pin.getFrameJacobian(pin_ctx.model, pin_ctx.data, pin_ctx.tcp_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    wrench_load = np.zeros(6)
    wrench_load[WRENCH_FZ_IDX] = -mass_kg * G_MS2
    return J.T @ wrench_load


def _fit_load_dependent_stribeck(
    dq: np.ndarray,
    N: np.ndarray,
    target: np.ndarray,
    prior: dict[str, float],
    regularization_weight: float = 10.0,
    kappa_max: float = 200.0,
    delta_max: float = 20.0,
    kappa_identifiability_min_n_range: float = 1e-3,
):
    """Fit (viscous_B, coulomb_Fc, stribeck_Fs, stribeck_vs, epsilon, delta, kappa)
    to pooled multi-load data, **anchored on the established no-load calibration**
    (``calibrate_so_dynamics`` / `calibration.py::_fit_model_b`, loaded via
    `friction_calibration.resolve_friction_parameters` as ``prior``).

    This procedure is deliberately **complementary**, not a from-scratch refit: the
    no-load sweep already identifies the friction *shape* well (it's the "well
    established and working" calibration) — what it structurally *cannot* identify
    is ``kappa``, because ``N`` never varies in an unloaded sweep (E006: "kappa ~= 0
    from unloaded calibration underestimates friction under load"). So here:

      - the six "shape" parameters (``viscous_B``/``coulomb_Fc``/``stribeck_Fs``/
        ``stribeck_vs``/``epsilon``/``delta``) start at the established prior and are
        only *fine-tuned* — pulled back toward it via ``regularization_weight`` (a
        Tikhonov/ridge term in the residual) — since this test's ~30s pooled window
        is far too little data to re-derive them better than the dedicated sweep did;
      - ``kappa`` starts near (but not at) the prior's ~0 value, is **not**
        regularised toward it (regularising a structurally-unidentifiable prior would
        just reproduce the ~0), and gets a much wider bound (``kappa_max``, default
        200 vs. the previous 50 — `shoulder_pan`/`shoulder_lift` were saturating at
        the old bound) so the multi-load data is free to pull it to its true value.

    This *is* the point of the experiment — everything else here exists to let
    ``kappa`` be identified; the rest of the model is inherited, not re-litigated.

    Identifiability gate
    --------------------
    For some joints the carried mass produces (near-)zero joint torque by pure
    kinematics — a vertical force at the TCP maps through ``J(q)^T`` to ~0 about
    e.g. `shoulder_pan`'s near-vertical axis or `gripper`'s axis, *regardless of
    q* — so ``N = |tau_load|`` never varies and ``kappa*N`` stays ~0 no matter
    what ``kappa`` is. Left free, the optimiser just walks `kappa` to whichever
    bound minimises the (entirely insensitive) regularisation/rounding residual —
    not a real fit. When ``ptp(|N|) < kappa_identifiability_min_n_range`` we pin
    ``kappa`` at the established (≈0) prior instead of reporting a meaningless
    bound value, and only fine-tune the six shape params for that joint.

    Returns a dict with `parameters`, `rmse`, `mae`, `r2`, `kappa_identifiable`.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError("scipy is required for load-dependent friction calibration fitting") from exc

    n_range = float(np.ptp(np.abs(N)))
    kappa_identifiable = n_range >= kappa_identifiability_min_n_range

    def _predict(params: np.ndarray) -> np.ndarray:
        viscous_B, coulomb_Fc, stribeck_Fs, stribeck_vs, epsilon, delta, kappa = params
        eps = max(float(epsilon), 1e-6)
        vs = max(float(stribeck_vs), 1e-6)
        d = max(float(delta), 0.5)
        stribeck_scale = coulomb_Fc + (stribeck_Fs - coulomb_Fc) * np.exp(-((np.abs(dq) / vs) ** d))
        tanh_term = np.tanh(dq / eps)
        return viscous_B * dq + stribeck_scale * tanh_term + kappa * np.abs(N) * tanh_term

    def residual(params: np.ndarray) -> np.ndarray:
        data_res = _predict(params) - target
        if regularization_weight > 0.0:
            viscous_B, coulomb_Fc, stribeck_Fs, stribeck_vs, epsilon, delta, _kappa = params
            w = np.sqrt(regularization_weight)
            # Fine-tune the *shape* params toward the established no-load calibration.
            # `kappa` is intentionally excluded — its no-load prior (~0) is exactly the
            # value E006 flagged as unidentifiable/wrong, so anchoring to it would
            # defeat the purpose of this test.
            reg_res = np.array([
                w * (viscous_B - prior["viscous_B"]) / max(abs(prior["viscous_B"]), 1e-6),
                w * (coulomb_Fc - prior["coulomb_Fc"]) / max(abs(prior["coulomb_Fc"]), 1e-6),
                w * (stribeck_Fs - prior["stribeck_Fs"]) / max(abs(prior["stribeck_Fs"]), 1e-6),
                w * (stribeck_vs - prior["stribeck_vs"]) / max(abs(prior["stribeck_vs"]), 1e-6),
                w * (epsilon - prior["epsilon"]) / max(abs(prior["epsilon"]), 1e-6),
                w * (delta - prior["delta"]) / max(abs(prior["delta"]), 1e-6),
            ])
            return np.concatenate([data_res, reg_res])
        return data_res

    prior_kappa = max(float(prior.get("kappa", 0.0)), 0.0)
    if kappa_identifiable:
        kappa_x0 = max(prior_kappa, 0.05)  # nudge off the unidentifiable ~0 prior
        kappa_lo, kappa_hi = 0.0, float(kappa_max)
    else:
        # Pin at the prior — an infinitesimal range keeps `least_squares` happy
        # (it requires lb < ub) without giving the optimiser room to wander.
        kappa_x0 = prior_kappa
        kappa_lo, kappa_hi = prior_kappa, prior_kappa + 1e-9

    x0 = np.array([
        prior["viscous_B"], prior["coulomb_Fc"], prior["stribeck_Fs"],
        prior["stribeck_vs"], prior["epsilon"], prior["delta"],
        kappa_x0,
    ], dtype=float)
    result = least_squares(
        residual,
        x0=x0,
        bounds=(
            np.array([0.0, 0.0, 0.0, 1e-4, 1e-4, 0.5, kappa_lo], dtype=float),
            np.array([10.0, 10.0, 10.0, 10.0, 1.0, float(delta_max), kappa_hi], dtype=float),
        ),
        loss="soft_l1",
    )
    viscous_B, coulomb_Fc, stribeck_Fs, stribeck_vs, epsilon, delta, kappa = result.x
    prediction = _predict(result.x)
    rmse = float(np.sqrt(np.mean((prediction - target) ** 2)))
    mae = float(np.mean(np.abs(prediction - target)))
    denom = float(np.sum((target - np.mean(target)) ** 2))
    r2 = 1.0 - float(np.sum((prediction - target) ** 2)) / denom if denom > 1e-12 else 0.0
    return {
        "parameters": {
            "viscous_B": float(viscous_B),
            "coulomb_Fc": float(coulomb_Fc),
            "stribeck_Fs": float(stribeck_Fs),
            "stribeck_vs": float(stribeck_vs),
            "epsilon": float(epsilon),
            "delta": float(delta),
            "kappa": float(kappa),
        },
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "kappa_identifiable": kappa_identifiable,
        "load_proxy_n_range_Nm": n_range,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_id", default="my_arm_002")
    parser.add_argument("--robot_type", default="so101_follower")
    parser.add_argument(
        "--dataset_root",
        required=True,
    )
    parser.add_argument("--dataset_repo_id", required=True)
    parser.add_argument("--output_dir", default="outputs/load_dependent_calibration")
    parser.add_argument(
        "--output",
        default=None,
        help="Calibration JSON path. Default: <output_dir>/<robot_id>_dynamics_load_dependent.json "
        "(kept SEPARATE from the live-loaded calibration so the old one stays the comparison baseline).",
    )
    parser.add_argument(
        "--window",
        nargs=2,
        type=float,
        default=[BOX_PICKED_UP_S, BOX_PLACED_DOWN_S],
        metavar=("BOX_PICKED_UP_S", "BOX_PLACED_DOWN_S"),
        help="Box-held window (s): frames outside it have an empty gripper, so `tau_load` "
        "must be zero there — only frames inside it get the known-mass gravity-load "
        "subtraction (and only they're pooled into the fit). Default [11, 55] is from "
        "direct observation of the new quasi-static recording; re-check if it drifts.",
    )
    parser.add_argument(
        "--regularization_weight",
        type=float,
        default=10.0,
        help="Ridge weight pulling the six 'shape' params (everything but kappa) back toward "
        "the established no-load calibration — makes this a *fine-tune*, not a from-scratch "
        "refit (this test's ~30s pooled window is far too little data to out-do the dedicated "
        "no-load sweep on those). Set to 0 to refit all 7 params freely from this data alone.",
    )
    parser.add_argument(
        "--kappa_max",
        type=float,
        default=200.0,
        help="Upper bound for kappa (load-coupling coefficient) — the one parameter this test "
        "exists to identify (the no-load sweep can't: N never varies there, so kappa~=0). "
        "Raised from the old single-condition-fit bound of 50, which shoulder_pan/"
        "shoulder_lift were saturating against.",
    )
    parser.add_argument(
        "--kappa_identifiability_min_n_range",
        type=float,
        default=1e-3,
        help="Minimum range (Nm) the known-load proxy `N=|tau_load|` must span across the 5 "
        "weight levels for `kappa` to be fittable for a joint. Below it, a vertical TCP "
        "load produces ~kinematically-zero torque about that joint's axis (e.g. "
        "`shoulder_pan`/`gripper` here: N is exactly/numerically 0 regardless of mass), so "
        "`kappa*N` can't be distinguished from 0 — `kappa` is pinned at the (~0) prior "
        "instead of being reported at a meaningless saturated-bound value.",
    )
    parser.add_argument("--show_progress", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    win_lo, win_hi = args.window

    # ── Imports (deferred — matches hpi_offline_weight_validation.py) ────────
    from lerobot.datasets import LeRobotDataset
    from lerobot.robots.so_follower.dynamics import build_recompute_context, iter_episode_frames
    from lerobot.robots.so_follower.dynamics.friction_calibration import (
        MODEL_B_NAME,
        resolve_friction_parameters,
        save_dynamics_calibration_payload,
    )

    print("Loading established no-load calibration as the fine-tuning prior (per joint) …")
    priors: dict[str, dict[str, float]] = {}
    for motor in MOTOR_NAMES:
        priors[motor] = resolve_friction_parameters(motor, robot_type=args.robot_type, robot_id=args.robot_id)
        p = priors[motor]
        print(
            f"  {motor:14s}  model={p['model_name']}  "
            f"viscous_B={p['viscous_B']:.4f}  coulomb_Fc={p['coulomb_Fc']:.4f}  "
            f"stribeck_Fs={p['stribeck_Fs']:.4f}  kappa={p['kappa']:.4f}"
        )

    print("Loading dataset …")
    ds = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    names = list(ds.meta.names["observation.state"])
    print(f"  {ds.num_episodes} episodes · {ds.num_frames} total frames · {ds.fps} Hz")
    if ds.num_episodes != len(LABEL_TO_TRUE_MASS_G):
        print(
            f"  WARNING: expected {len(LABEL_TO_TRUE_MASS_G)} episodes "
            f"(one per {sorted(LABEL_TO_TRUE_MASS_G)} g level), found {ds.num_episodes}."
        )

    print("Building recompute context (LPF 8/5/5 Hz, fair-comparison config) …")
    ctx = build_recompute_context(
        robot_id=args.robot_id,
        robot_type=args.robot_type,
        sample_hz=30.0,
        velocity_filter_cutoff_hz=8.0,
        current_filter_cutoff_hz=5.0,
        acceleration_filter_cutoff_hz=5.0,
    )
    print("  Ready.\n")

    # ── Pass 1: collect (dq, N, target) samples per joint, pooled over episodes ──
    # samples[joint_name] -> list of (episode_index, true_mass_g, dq, N, target)
    samples: dict[str, list[tuple[int, float, float, float, float]]] = {m: [] for m in MOTOR_NAMES}

    for ep_idx in range(ds.num_episodes):
        ep_row = ds.meta.episodes[ep_idx]
        tasks = ep_row.get("tasks", [])
        task_str = tasks[0] if tasks else ""
        label = _parse_label(task_str)
        true_mass_g = LABEL_TO_TRUE_MASS_G.get(label)
        if true_mass_g is None:
            print(f"  Skipping ep {ep_idx}: unknown weight label {label!r} (task={task_str!r})")
            continue
        mass_kg = true_mass_g / 1000.0

        ctx.reset()
        n_loaded = 0
        for frame_idx, (_rel_idx, frame) in enumerate(iter_episode_frames(ds, ep_idx)):
            # `iter_episode_frames` yields *global* dataset indices (not episode-relative —
            # see offline_recompute.py:175), so the in-episode timestamp must come from the
            # enumeration position, not from `_rel_idx`. Using `_rel_idx / fps` directly only
            # produced a correct window for episode 0 (which starts at global index 0); every
            # other episode's frames landed far outside [win_lo, win_hi] and contributed zero
            # samples, leaving `kappa` unidentified (single-load fit).
            t = frame_idx / ds.fps
            out = ctx.step(frame, names, t=t)
            if not (win_lo <= t <= win_hi):
                continue

            q = np.deg2rad([frame["observation.state"][names.index(f"{m}.pos")] for m in MOTOR_NAMES])
            dq = np.asarray(out["vel_rad"])
            tau_motor = np.asarray(out["tau_motor"])
            tau_gravity = np.asarray(out["tau_gravity"])
            tau_coriolis = np.asarray(out["tau_coriolis"])
            tau_load = _load_induced_joint_torque(ctx.pin_ctx, q, mass_kg)

            # Quasi-static residual: tau_friction ~= tau_motor - G - C - load  (qdd ~= 0)
            target_friction = tau_motor - tau_gravity - tau_coriolis - tau_load

            for j, motor in enumerate(MOTOR_NAMES):
                samples[motor].append(
                    (ep_idx, true_mass_g, float(dq[j]), float(abs(tau_load[j])), float(target_friction[j]))
                )
            n_loaded += 1

        if args.show_progress:
            print(f"  ep {ep_idx}  label=w:{label}g  true_mass={true_mass_g:.1f} g  "
                  f"loaded-window frames={n_loaded}")

    # ── Pass 2: fit per joint, pooled across all episodes/loads ──────────────
    print("\nFitting load-dependent Stribeck model per joint (pooled across all weight levels) …")
    fit_fields = [
        "joint", "n_samples", "n_episodes",
        "viscous_B", "coulomb_Fc", "stribeck_Fs", "stribeck_vs", "epsilon", "delta", "kappa",
        "rmse", "mae", "r2", "kappa_identifiable", "load_proxy_n_range_Nm",
    ]
    sample_fields = ["joint", "episode_index", "true_mass_g", "dq_rad_s", "N_load_Nm", "target_friction_Nm"]

    per_motor_payload: dict[str, dict] = {}
    fit_rows: list[dict] = []

    with open(out_dir / "per_frame_samples.csv", "w", newline="") as sf:
        sample_writer = csv.DictWriter(sf, fieldnames=sample_fields)
        sample_writer.writeheader()

        for motor in MOTOR_NAMES:
            rows = samples[motor]
            if len(rows) < 20:
                print(f"  {motor}: only {len(rows)} samples in loaded window — skipping fit")
                continue

            ep_idxs, masses, dq_arr, N_arr, target_arr = (np.asarray(col) for col in zip(*rows))
            for ep_idx, mass_g, dq_v, N_v, tgt_v in rows:
                sample_writer.writerow({
                    "joint": motor, "episode_index": ep_idx, "true_mass_g": mass_g,
                    "dq_rad_s": dq_v, "N_load_Nm": N_v, "target_friction_Nm": tgt_v,
                })

            fit = _fit_load_dependent_stribeck(
                dq_arr, N_arr, target_arr,
                prior=priors[motor],
                regularization_weight=args.regularization_weight,
                kappa_max=args.kappa_max,
                kappa_identifiability_min_n_range=args.kappa_identifiability_min_n_range,
            )
            n_episodes = len(np.unique(ep_idxs))
            id_tag = "fit" if fit["kappa_identifiable"] else "PINNED@prior (N~=0, unidentifiable)"
            print(
                f"  {motor:14s}  n={len(rows):5d} ({n_episodes} loads)  "
                f"N_range={fit['load_proxy_n_range_Nm']:.4f} Nm  "
                f"kappa={fit['parameters']['kappa']:.4f} [{id_tag}]  "
                f"rmse={fit['rmse']:.4f}  r2={fit['r2']:.3f}"
            )
            fit_rows.append({
                "joint": motor, "n_samples": len(rows), "n_episodes": n_episodes,
                **fit["parameters"], "rmse": fit["rmse"], "mae": fit["mae"], "r2": fit["r2"],
                "kappa_identifiable": fit["kappa_identifiable"],
                "load_proxy_n_range_Nm": fit["load_proxy_n_range_Nm"],
            })
            per_motor_payload[motor] = {
                "selected_model": MODEL_B_NAME,
                "models": {MODEL_B_NAME: fit["parameters"]},
                "prior": priors[motor],
                "fit_quality": {
                    "rmse": fit["rmse"], "mae": fit["mae"], "r2": fit["r2"],
                    "n_samples": len(rows), "n_load_levels": n_episodes,
                    "kappa_identifiable": fit["kappa_identifiable"],
                    "load_proxy_n_range_Nm": fit["load_proxy_n_range_Nm"],
                },
            }

    with open(out_dir / "per_joint_fit.csv", "w", newline="") as ff:
        fit_writer = csv.DictWriter(ff, fieldnames=fit_fields)
        fit_writer.writeheader()
        fit_writer.writerows(fit_rows)

    # ── Write calibration payload (separate file — old calibration stays baseline) ──
    payload = {
        "robot_id": args.robot_id,
        "robot_type": args.robot_type,
        "selected_model": MODEL_B_NAME,
        "calibration_method": "load_dependent_offline_fit_E021",
        "source_dataset_repo_id": args.dataset_repo_id,
        "source_dataset_root": str(args.dataset_root),
        "loaded_window_s": [win_lo, win_hi],
        "weight_levels_g": sorted(LABEL_TO_TRUE_MASS_G.values()),
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        **per_motor_payload,
    }
    out_path = Path(args.output) if args.output else out_dir / f"{args.robot_id}_dynamics_load_dependent.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))

    print(f"\nWrote:")
    print(f"  {out_dir / 'per_frame_samples.csv'}")
    print(f"  {out_dir / 'per_joint_fit.csv'}")
    print(f"  {out_path}")
    print(
        "\nNOTE: this JSON is intentionally written outside the live calibration cache "
        f"({save_dynamics_calibration_payload.__module__}.build_dynamics_calibration_path) "
        "so the existing single-condition calibration remains the E021-item-4 comparison "
        "baseline. To evaluate the new load-dependent calibration in the L0/L1/L2 table "
        "(E006/E009 style), point hpi_offline_weight_validation.py's RecomputeContext at "
        "this payload — e.g. via a --calibration_override flag (TODO) or by temporarily "
        "copying it into the live cache path for an A/B run."
    )


if __name__ == "__main__":
    main()
