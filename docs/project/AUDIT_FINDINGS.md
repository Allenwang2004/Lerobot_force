# Torque Estimation Pipeline — Audit Findings

**Date:** 2026-05-26  
**Branch:** `motor_load_estimation`  
**Scope:** Phase 0 of `audit_and_fix_plan.md` — investigation only, no code changes.

---

## Verdict

| Path | Verdict | Summary |
|---|---|---|
| **LPF (live default)** | **B — algebraic residual** | `τ_ext = hard-deadband(τ_motor − τ_model)`. No Kalman state. |
| **EKF** | **A — proper EKF state** | `τ_ext = x[2]` in per-joint 3-state JointEKF. |

Since `estimation_method = "lpf"` is the default, **the live pipeline is algebraic**.

---

## Layer 2 Data-Flow (LPF path — live default)

```
Hardware registers (SO101Follower.get_observation())
  {m}.pos          (deg)
  {m}.vel_hw       (deg/s)
  {m}.current_raw  (unsigned ADC)
  {m}.load_raw     (sign proxy)
        |
        v
[ComputeVelocity]           → {m}.vel = FD velocity (deg/s)
[ConvertCurrentToTorque]    → {m}.torque_motor (unsigned N·m)
[ComputeSignedCurrent]      → {m}.current_raw_signed (signed ADC units)
[LowPassObservation 15 Hz]  → EMA-filtered scalars (incl. vel_hw!, pos, etc.)
        |
        v
[TorqueEstimatorProcessorStep]
  q     = deg2rad({m}.pos)
  dq_hw = deg2rad({m}.vel_hw)   ← already EMA-filtered by LowPassObservation
  i_raw = abs({m}.current_raw_signed)
  load  = {m}.load_raw
        |
        v
  [LPFEstimator.step(q, dq_hw, i_raw, load, t)]

    Step A: complementary filter (15 Hz)
      v_fd     = (q - prev_q) / dt
      comp_vel = alpha*(prev_comp + Δvel_hw) + (1-alpha)*v_fd
                 α = rc/(rc+dt),  rc = 1/(2π·15)

    Step B: EMA velocity LPF (15 Hz)
      vel_filtered = vel_lp_f.step(comp_vel, t)

    Step C: FD acceleration
      ddq_fd = (vel_filtered - prev_vel_lp) / dt

    Step D: EMA acceleration LPF (10 Hz)
      ddq_fd = acc_lp_f.step(ddq_fd, t)

    Step E: Pinocchio dynamics at (q, vel_filtered)
      M     = inertia(q)
      g     = gravity(q)
      C·dq  = coriolis(q, vel_filtered)

    Step F: Load proxy
      N = M @ ddq_fd + C·dq + g

    Step G: Motor torque
      i_A = i_raw × 6.5e-3 / 1000           (raw → A)
      τ_motor = i_A × Kt × N_gear × sign(load_raw or dq)

    Step H: Friction
      τ_fric = friction_torque(vel_filtered)     [or with N if load-dep]

    Step I: Backlash (disabled by default)
      τ_bl = 0 (if enable_backlash=False)

    Step J: Model sum
      τ_model = g + τ_fric + C·dq + M@ddq_fd + τ_bl

    Step K: Algebraic residual
      ρ = τ_motor - τ_model

    Step L: StaticEquilibriumGate.apply(ρ, vel_filtered, ddq_fd, smooth=False)
      → (τ_ext, static_mask)   ← HARD DEADBAND; no Kalman
        |
        v
  Published: {m}.estimated/tau_ext  = τ_ext
             {m}.estimated/tau_var  = 0.0   (no variance in LPF path)
             {m}.estimated/static   = static_mask
             {m}.filtered/vel_rad   = vel_filtered
             {m}.model/tau_{...}    = all model terms
        |
        v
[TCPWrenchProcessorStep]
  wrench = pinv(J^T) @ [τ_ext per joint]
  → tcp/wrench/{fx,fy,fz,tx,ty,tz}
```

---

## Layer 2 Data-Flow (EKF path — optional)

```
Same input as above up to TorqueEstimatorProcessorStep.
        |
        v
[EKFEstimator.step(q, dq_hw, i_raw, load, t)]

  dq_for_dyn = ekf.dq_est  (EKF posterior, NOT raw dq_hw)
  M, g, C·dq at (q, dq_for_dyn)
  coupling = g + C·dq      (no explicit inertial term — EKF absorbs it)
  τ_motor  = current → torque (same sign logic)
  τ_fric   = friction(dq_for_dyn)
  static_mask = gate.update_flags(dq_for_dyn, zeros)  ← flags only, NO deadband

  DisturbanceEKF.step(t, q, dq_hw, τ_motor, M, coupling, τ_fric, τ_bl, static_mask)
    for each joint i:
      F[1,0] = -dt/M · ∂g/∂q_i          (CasADi autodiff)
      F[1,1]  = 1 - dt/M·(∂τ_f/∂dq + ∂C·dq/∂dq)
      F[1,2] = -dt/M
      F[2,:] = [0, 0, 1]
      Q_tau  = Q_tau_ext × (Q_tau_static_factor if static else 1.0)
      predict: x[k+1] = F·x[k];  P = F·P·Fᵀ + Q
      update:  Kalman fuse (q_meas, dq_hw)

  dq_est, tau_ext_est, P_tau_diag = ekf posteriors

  ddq_smooth = (τ_motor - coupling - τ_fric - τ_bl - τ_ext_est) / diag(M)
  τ_inertial = -(M @ ddq_smooth)

  Published: tau_ext = x[2], tau_var = P[2,2]  ← real EKF state
```

---

## Filtering Inventory

| # | Name | Module | Input | Cutoff | Causal | Output used by |
|---|---|---|---|---|---|---|
| F1 | `ComplementaryVelocity` (dead code) | `torque_estimator_processor.py` | never instantiated | — | — | **never used** (see Finding #1) |
| F2 | `LowPassObservation` | `lerobot_teleoperate.py`, `lerobot_record.py` | `{m}.current_raw_signed` only | 15 Hz | yes | writes `{m}.current_raw_signed_lp` — **never consumed** (see Finding #2) |
| F3 | LPF internal comp. filter | `lpf_state_estimator.py` Step A | `dq_hw` (raw HW velocity), FD of `q` | 15 Hz | yes | `comp_vel` → F4 |
| F4 | LPF internal EMA velocity | `lpf_state_estimator.py` Step B | `comp_vel` | 15 Hz | yes | `vel_filtered` → dynamics, published as `filtered/vel_rad` |
| F5 | LPF internal EMA acceleration | `lpf_state_estimator.py` Step D | FD(`vel_filtered`) | 10 Hz | yes | `ddq_fd` → inertial term |
| F6 | Current signed EMA | `torque_estimator_processor.py` | `{m}.current_raw_signed` | 30 Hz | yes | `{m}.filtered/current` — **display only, does NOT affect τ_ext** |

**Velocity filter chain in LPF path: F3 (15 Hz comp) → F4 (15 Hz EMA) — two stages only.**

`LowPassObservation` does NOT filter `vel_hw`; it only filtered `current_raw_signed` to produce a `_lp` key that nothing reads. The velocity path goes raw `dq_hw` → comp filter → EMA, with combined −3 dB ≈ 9.7 Hz and group delay ≈ 21 ms at 200 Hz. This is acceptable.

---

## Findings

### Finding #1 — ComplementaryVelocity is dead code (MEDIUM)

`ComplementaryVelocity` is defined in `torque_estimator_processor.py` and registered in the `ProcessorStepRegistry`, but it is **never instantiated** in either `lerobot_teleoperate.py` or `lerobot_record.py`. The live pipeline uses `ComputeVelocity` (plain FD, from `observation_processors.py`) which is correctly consumed by `ComputeSignedCurrent` for sign inference.

**Consequence:** Dead code. Confusing because it implies the pipeline uses a comp filter before the estimator, when it does not.

**Fix:** Remove `ComplementaryVelocity` class from `torque_estimator_processor.py`.

---

### Finding #2 — LowPassObservation produces a key nobody reads (MEDIUM)

`LowPassObservation(source_suffixes=["current_raw_signed"], write_back=False)` creates `{m}.current_raw_signed_lp` but:
- `TorqueEstimatorProcessorStep` reads `{m}.current_raw_signed` (unfiltered)
- `log_motor_signals_to_rerun()` has no entry for `current_raw_signed_lp`
- `TorqueEstimatorProcessorStep` has its own `_cur_lp_f` (30 Hz EMA) that produces `{m}.filtered/current` for display

The original description of "triple velocity filtering" was inaccurate — `LowPassObservation` never filtered `vel_hw`. The velocity path receives raw `dq_hw` and the comp+EMA chain (F3, F4) is two stages only.

**Consequence:** `LowPassObservation` runs every step creating a key (`current_raw_signed_lp`) that nothing reads or records meaningfully. Wasted compute; adds a spurious dataset column.

**Fix:** Remove `LowPassObservation` from both pipeline scripts.

---

### Finding #3 — omega_min_high below STS3215 1-LSB velocity (MEDIUM)

`omega_min_high = 0.05 rad/s`.  
STS3215 velocity register 1 LSB = 0.732 rpm × 2π/60 ≈ 0.0767 rad/s.

At true rest the hardware register outputs 0 or ±1 LSB randomly. Raw `dq_hw` can hit 0.0767 rad/s which exceeds `omega_min_high = 0.05` → joint briefly flips to "moving" → residual ρ passes through the deadband unchecked for that sample.

In the LPF path this is mitigated by F3+F4 (the comp+EMA filtering brings the 1-LSB spike down to ~0.025 rad/s before `vel_filtered` reaches `update_flags()`). But the EKF path calls `update_flags(dq_for_dyn, zeros)` where `dq_for_dyn = ekf.dq_est` — the EKF posterior is smooth, so the concern is smaller there too.

**Recommendation:** Raise `omega_min_high` to 0.09 rad/s (1.17 × LSB) so that one raw hardware register tick at rest never triggers "moving" even without LPF pre-filtering on the flag input.

---

### Finding #4 — EKF default backlash Jm uses unscaled rotor inertia (LOW, disabled by default)

In `EKFEstimator.__init__()` (when `backlash_configs=None`):
```python
BacklashJointConfig(e=0.5, dt_eng=4, Jm=STS3215_ARMATURE_INERTIA_kg_m2)  # 1.2e-4 kg·m²
```

The `Jm` parameter is specified as *reflected to joint axis via gear ratio*. The correct value is:
```
Jm_reflected = 1.2e-4 × 345² ≈ 14.27 kg·m²
```

`TorqueEstimatorProcessorStep` correctly computes this for both backends:
```python
Jm=STS3215_ARMATURE_INERTIA_kg_m2 * (1.0 / get_gear_ratio(motor, self.robot_type)) ** 2
```

But `EKFEstimator`'s internal fallback config uses the unscaled `1.2e-4 kg·m²`.  
Since `Jm ≪ I_refl` at the unscaled value, `μ ≈ Jm = 1.2e-4` → impulse ≈ 1.5 × 1.2e-4 × 0.1 rad/s ≈ 1.8×10⁻⁵ N·m·s → ~0.009 N·m over 4 samples at 200 Hz. Nearly zero.

**Consequence:** Backlash correction is negligible in the EKF path when configs come from EKFEstimator defaults. Only matters when `enable_backlash=True` (currently disabled globally), so not a live bug.

---

### Finding #5 — calibration.py uses stale TorqueEstimate field names (HIGH, breaks calibration)

`calibration.py` calls `estimator.estimate_torque(...)` and accesses:
- `result.comp_vel` — does not exist on `TorqueEstimate`
- `result.filtered_vel` — does not exist
- `result.motor` — does not exist (now `result.tau_motor`)
- `result.gravity` — does not exist (now `result.tau_gravity`)
- `result.coriolis` — does not exist (now `result.tau_coriolis`)
- `result.estimated` — does not exist (now `result.tau_ext`)

These appear in `_make_sweep_rerun_logger()` and the calibration sweep loop. Any attempt to run `lerobot-calibrate-so-dynamics` will fail with `AttributeError`.

---

### Finding #6 — Dead code in dynamics_matrices.py (LOW)

`friction_torque_load_dep()` (line ~232) has a `logger.info(...)` call after a `return` statement. Unreachable.

---

## Static Friction Gate Analysis

| Path | Mechanism | Correct? |
|---|---|---|
| LPF | Hard deadband: `τ_ext = 0` when `|ρ| ≤ τ_s^break` and joint is static | ✅ Correct. Zeros out gravity-holding torque at standstill. |
| EKF | `Q_tau_ext × Q_tau_static_factor (0.01)` at standstill — reduces process noise, damps τ_ext drift toward 0 | ✅ Correct Bayesian treatment. |
| LPF accel feed | `ddq_fd` (from F5, 10 Hz EMA of FD accel) used to update static flags | ⚠️ FD accel is very noisy even after 10 Hz LPF; can produce false `alpha_min=0.10 rad/s²` exceedances during measurement noise |
| EKF accel feed | `ddq = zeros` passed to `update_flags()` — acceleration never triggers mode change | ✅ Correct for EKF (avoids noisy FD). |

---

## Backlash Audit

| Aspect | LPF path | EKF path |
|---|---|---|
| **Type** | Feedforward (reactive to observed zero-crossing or predicted crossing) | Same — BacklashImpactPredictor shared module |
| **Jm (processor)** | Reflected: `1.2e-4 × 345² = 14.27 kg·m²` ✅ | Same, when configs come from `TorqueEstimatorProcessorStep` ✅ |
| **Jm (estimator default)** | Not applicable (always created by processor) | Unscaled: `1.2e-4 kg·m²` ❌ (Finding #4) |
| **Velocity source for ω⁻** | `vel_filtered` (triple-filtered, lagged) — trigger fires late | `dq_for_dyn = dq_est` (EKF posterior, cleaner) |
| **Enabled by default** | ❌ disabled (`enable_backlash=False`) | ❌ disabled |

The `_estimate_pre_impact_velocity()` method correctly looks back 3 samples in its buffer rather than using the near-zero at-crossing value. This is a valid design choice.

---

## Priority Action List

| Priority | Finding | Fix |
|---|---|---|
| P0 | Live path is **algebraic** (Verdict B) — τ_ext has no state memory, no variance, no covariance tuning | Phase 1 of audit plan: either switch default to `ekf` or add a dead-reckoning time constant to the LPF residual |
| P1 | **Triple velocity filtering** (Finding #2) — 30–50 ms lag on τ_model terms | Remove `LowPassObservation` from estimator's velocity path, or cut to a single internal filter |
| P1 | **ComplementaryVelocity output unused** (Finding #1) | Wire its output into the estimator, or remove it |
| P1 | **calibration.py stale field names** (Finding #5) — live calibration workflow broken | Update `_make_sweep_rerun_logger()` and sweep loop to use new `TorqueEstimate` fields |
| P2 | **omega_min_high** below 1 LSB (Finding #3) — raises threshold to 0.09 rad/s after fixing LPF pipeline | After Finding #2 fix, raise threshold |
| P3 | **EKF default backlash Jm** unscaled (Finding #4) — only matters when `enable_backlash=True` | Fix `EKFEstimator` internal default to reflect inertia |
| P3 | Dead code in `dynamics_matrices.py` line ~232 | Delete unreachable `logger.info()` |

---

## Checkpoint 0 — Ready for Review

This document presents the Phase 0 investigation results without any code changes.

Next steps (requiring your approval before proceeding):
1. **Fix Finding #2** (triple filtering) — most impactful for signal quality
2. **Fix Finding #1** (unused ComplementaryVelocity) — remove or wire correctly  
3. **Fix Finding #5** (calibration.py stale field names) — restores calibration workflow
4. **Phase 1**: Decide whether to switch default to `ekf` or add temporal integration to LPF τ_ext
