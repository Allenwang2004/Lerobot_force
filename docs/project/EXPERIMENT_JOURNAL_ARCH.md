# Experiment Journal — Volume II: Architecture Phase (HPI-exploiting policies)

> **Continuation of [`EXPERIMENT_JOURNAL.md`](./EXPERIMENT_JOURNAL.md) (Volume I, CLOSED).**
> Volume I established the *signal* (physics-informed external-torque estimation, L0/L1/L2) and its
> *value* for flat-state ACT (V0/V2/V3) — that work is submitted as the RSS 2026 workshop paper.
> **Volume II shifts the question from "is the signal useful?" to "what architecture best
> exploits it?"** Numbering continues at **E029**.

**Project:** Physics-informed external torque estimation for contact-aware manipulation
**Arm:** SO-101 Follower · `robot_id: my_arm_001` · port `/dev/ttyACM0`
**Repos:** `hpi_act` worktree (ACT) · `pi0_hpi` (π₀) · base `motor_load_estimation`
**Paper target:** follow-on (architecture contribution) — venue TBD

---

## Carry-over context from Volume I (what Volume II must beat / fix)

The architecture work is measured against these Volume I findings (E025/E026/E028):

1. **Flat-concat V2 is the architecture to beat.** Pos + 9D L2 HPI concatenated into
   `observation.state` (15D) is the current best: 100%→100% grasp success across the eraser change —
   the headline robustness result. Any new architecture must match or beat this.

2. **The TA-VLA-style obs+obj token *regressed* on grasp robustness (E028).** Routing HPI through a
   separate token + flatten-MLP adapter dropped alt-eraser grasp to 67–75% (vs flat V2's 100%) and
   reintroduced `no_grasp` failures. Operator mechanism: *"failed to grasp, it relied too much on
   the previously learned height."* → the dedicated token, as built, **weakened** the
   force→grasp-adaptation coupling. Volume II's job is to fix this.

3. **Tri-shape planning lock-in is architecture-independent.** All five Volume I variants collapse
   on tri (the policy "entertains itself with the top/centre S and can't move to the next"). This is
   a **data-distribution + observability** problem, and a key target for the gating module (position
   vs force mode).

4. **The current HPI window is coarse and desynchronized.** 10 frames subsampled over 2 s (~6.7-frame
   gaps), flattened with no temporal modeling, feeding a model that commits 100-frame (~3.3 s) action
   chunks on a single observation. Fast transients (grasp failure → τ_ext→0 in <0.5 s) fall between
   samples and are detected too late to trigger recovery within the committed chunk.

5. **Confounds to remove before any architecture claim:** degraded gripper servo (id=6) and fixed
   colour ordering (blue always last → always worst, a within-block heating artifact, *not* the
   operator's cable-colour hypothesis — refuted by the data in E028).

---

## E030 — Estimator foundation: 4-state disturbance-observer EKF (the τ_ext base for all Volume II work)

**Date:** 2026-06-12
**Type:** analysis · estimator redesign · calibration validation
**Status:** completed — committed to all 5 branches (`EKF_SOARM101` source, `motor_load_estimation`, `hpi_act`, `pi0_hpi`, `Force_Feedback_SOARM101`)
**Placement note:** logged *before* E029 in this file (out of E-number order) because every Volume II
architecture experiment consumes the τ_ext / HPI signal this entry defines — estimator precision is
the floor on everything that follows. Volume I context: E001 (friction calibration), E006/E007/E024
(L0–L3 weight-validation ladder), E023 (load-dependent κ calibration).

**Goal:** replace the Volume I LPF residual estimator with a properly tuned, physically grounded
estimator that is (a) smoother in free space, (b) faithful to real external loads, and (c) robust
enough to be the default in every recording/eval script — then validate it against the known-mass
ground-truth datasets and re-derive the recorded experiment data with it.

---

### Final design (what ships)

A per-joint **4-state disturbance-observer EKF** (`ekf_state_estimator.py`), state
`x = [q, dq, τ_motor, τ_ext]`, with the external torque carried explicitly in the process model:

```
M(q)·ddq = τ_motor − (G + C·dq) − τ_friction − τ_ext
```

- `q, dq` measured from the position/velocity registers; `τ_motor` measured from current
  (Kt × gear ratio, current clamped to stall); `τ_ext` is **unmeasured** — inferred through the
  velocity dynamics. Under a static load (high current, no acceleration) the filter satisfies both
  the current and the velocity measurements by attributing the imbalance to `τ_ext` directly.
- `τ_ext` is reported **from the state** (x[3]), not as a residual; `tau_var` = P[3,3].
- Linearisation uses **exact CasADi Jacobians** (∂G/∂q, ∂(C·dq)/∂dq, ∂τ_f/∂dq, ±1/M); M/G/C run
  the symbolic path (analytic rnea Coriolis — no finite-difference noise), with optional native
  `.so` codegen (~4.8× faster M/G/C).
- Estimation is **synchronous**: one filter step per control-loop measurement (~30 Hz). No
  background thread.
- The LPF estimator is retained as the **automatic fallback** (numerical Pinocchio dynamics +
  finite-difference/complementary filtering, no CasADi dependency) and as the A/B comparison
  baseline in `benchmark_estimators`.

### Change log — every final change and why

| # | Change | Reasoning (what forced it) |
|---|--------|----------------------------|
| 1 | **τ_ext as a 4th EKF state** (disturbance observer), not an output residual | The intermediate 3-state "residual smoother" design (x=[q,dq,τ_motor], τ_ext = τ_motor − model) was the smoothest estimator tested (free RMS 0.073) but captured only **24% of true load** (slope 0.219, η_implied 4.56 — non-physical): with no τ_ext term in the dynamics, the velocity measurement forces the filter to *attenuate τ_motor* to explain a static load. Tightening R_τ_motor recovered load only by destroying smoothness (Pareto-dominated by the LPF everywhere). The DOB form decouples the two axes: load slope stays 0.92–0.96 across the whole Q_τ_ext sweep. |
| 2 | **Synchronous stepping; `RawMotorSampler` deleted** (~680 LOC incl. tests) | Re-stepping the filter on zero-order-held samples at 200 Hz makes the forward-dynamics prediction overshoot between real measurements — worst on the lowest-inertia joint: shoulder_pan corr(τ_motor, τ_model) **+0.994 → −0.147** (the "reversed shoulder_pan plots" observed live). With one step per fresh measurement the 200 Hz path reproduces the clean 30 Hz path bit-for-bit — the thread bought nothing. Smoothness comes from the filter, not oversampling. |
| 3 | **Symbolic M/G/C routing + analytic Coriolis + codegen path** | The estimator previously mixed numerical M/G/C (finite-difference Coriolis, ε=1e-7) with symbolic EKF Jacobians — two disagreeing sources of truth and a noise injection. Now one symbolic model feeds values *and* Jacobians; `compile_and_load_codegen()` (sha256(urdf)+casadi-version cache) gives ~4.8× on M/G/C when gcc is available. |
| 4 | **Gearbox-efficiency η + stall-torque current clamp** (`motor_parameters.py`) | Fixes "estimated forces bigger than physically possible": current→torque used ideal Kt·N with no ceiling. The known-load regression measures η_implied ≈ **1.06** (physically consistent), so η defaults to 1.0 — no rescaling — keeping all existing friction calibrations valid; the clamp bounds spikes at the motor's stall capability. |
| 5 | **Noise defaults from spec + data** (the shipped optimum): R_q = 5.9e-7 rad² (½ position LSB), R_dq = 0.013 (rad/s)² (1.5 velocity LSB), R_τ_motor = 0.05 (N·m)², Q_dq = 0.051, Q_τ_motor = 5e-3, **Q_τ_ext = 1e-2** | R from STS3215 register quantisation, cross-checked against measured static-hold noise floors (no excess noise found). Q_τ_motor/R_τ_motor from the free-space NIS/smoothness sweep. Q_τ_ext from a joint sweep of free-space RMS *and* load slope: in the DOB they are decoupled (slope ~0.93–0.96 everywhere), so 1e-2 is chosen at the smoothness/contact-bandwidth knee. Verified identical in `EKFConfig`, the processor, `replay_motor_bus`, `benchmark_estimators`. |
| 6 | **Friction-Jacobian velocity floor + clamp** (`_FRICTION_JAC_DQ_FLOOR=0.05` rad/s, `_FRICTION_JAC_MAX=50`) | The load-dependent friction term κ·\|N\|·tanh(dq/ε) has derivative ∝ κ·\|N\|/ε that spikes to O(10³) inside \|dq\|<ε; through a low-inertia joint this blew the covariance up to NaN **on a valid κ calibration** (found the moment Cal B was plugged in). The standstill regime is owned by the static gate, not the kinetic linearisation, so the Jacobian is evaluated at a floored \|dq\| and clamped. Without this fix the EKF cannot use L3-style calibrations at all. |
| 7 | **`use_static_gate` toggle on both estimators** | Needed for clean calibration ablations. Finding (8-run study, gated/ungated × default/calibrated × EKF/LPF): the static gate *helps* with URDF-default friction (weight MAE 3.3 vs 5.0 g) but *hurts* with the κ load-dependent calibration (EKF 8.1 vs 5.4 g; LPF 10.6 vs 5.6 g) — the gate's standstill absorption scales with load through κ·N and injects a load-dependent bias. Default stays gated (correct for the shipped no-load-κ live calibration); ungated is the right setting when running κ-calibrated models. |
| 8 | **EKF default in every torque-estimator script + LPF auto-fallback** | `lerobot-record`, `lerobot-replay`, `lerobot-teleoperate`, `rollout/context.py`, `replay_motor_bus` all default `estimation_method="ekf"`. The processor detects a missing CasADi (or any EKF init failure) and **falls back to the LPF with numerical differentiation**, logging a clear warning — torque estimation never silently dies on an environment without CasADi. Verified by import-blocking test. |
| 9 | **Dataset re-derivation tool** (`scripts/hpi_recompute_dataset_ekf.py`) | The 100-episode `hpi_boxes_standard` recording carries LPF-era derived columns. The tool rebuilds `filtered/*`, `model/*`, `estimated/tau_ext`, `tcp/wrench/*`, `observation.hpi` from the **raw** registers through the new EKF (per-episode reset, dataset timestamps), preserves raw/action/video bytes, and recomputes per-episode + global stats → `hpi_boxes_standard_ekf`. Volume II trains on EKF-quality signals without re-recording. |
| 10 | **Tuning/validation harnesses** (`scripts/hpi_ekf_tune.py`, `scripts/hpi_friction_refit.py`) | Reproducible η-fit / R-from-static / NIS-consistency sweeps, and a free-space friction re-fit (the E021 sweep's overfit `viscous_B=1.78` on shoulder_lift is re-derivable from any ~1 min free-space recording). |

### Incremental results (why each decision was taken)

Known-load protocol: `hpi_boxes_ground_truth_replay_qs` (same trajectory replayed at 0/1/48.1/101.6/202.9 g,
loaded window [11,55] s), τ_ext → TCP F_z via J^T DLS; free-space = `so101_freespace` (3 eps).
"slope" = fit of mean F_z vs true weight (ideal 1.0); "MAE" = baseline-subtracted weight error vs the 0 g episode.

| Stage | free-space RMS (N·m) | load slope | load R² | weight MAE | Verdict |
|---|---|---|---|---|---|
| **LPF** (Vol I production, live calibration) | 0.186 | 0.916 | 0.9985 | 9.9 g | reference |
| EKF v1 — 3-state residual smoother | **0.073** | 0.219 | 0.9924 | 68.4 g | smoothest ever, but explains away real load → **rejected** |
| EKF v1 + R_τ_motor tightened ×50 | 0.265 | 0.780 | 0.9974 | — | load partially restored only by giving up all smoothness → structural, not tunable → **redesign** |
| **EKF v2 — 4-state DOB** (Q_τ_ext=0.02) | 0.222 | 0.940 | 0.9996 | 5.8 g | load fidelity restored at LPF-level smoothness |
| **EKF v2 tuned (Q_τ_ext=1e-2) — SHIPPED** | 0.217 | 0.934 | 0.9996 | **5.4 g** | Pareto-beats LPF on load accuracy; per-joint sanity: shoulder_pan ≈ 0 under vertical load (corr +0.97, not reversed), lift/elbow monotone with mass |

200 Hz held-sample fix (decision #2): total free-space τ_ext RMS 0.073 → 0.268 (×3.66) when re-stepping
on held samples; shoulder_pan corr +0.994 → −0.147. With `hold=False` the fast path equals the clean
path exactly → thread removed outright.

### Calibration study — buying back the L3 (load-conditioned) calibration

Volume I E024 concluded that **L3** (the E023 κ calibration) delivered a real, physically-correct
*bias* correction (0 g phantom load −26 g → −1.9 g) but **lost on absolute error** at light loads
because the deployment-time κ·N term injected the noisy FD kinematic proxy into every frame —
"a genuine calibration↔deployment identifiability gap… a mass-aware iterative estimator … beyond
this experiment's scope." Vol I L3 `abs_err_median` remained **125–222 g**.

Re-running the two-step calibration on the new estimator stack (Cal A = Stribeck shape params
{B, F_c, F_s, v_s} from the 3 free-space episodes; Cal B = Cal A prior + κ from the known-weight
episodes — κ: lift 0.54, elbow 1.09, wrist_flex 0.74; pan/roll/gripper pinned ≈0, N-unidentifiable),
**steady-state weight error with NO baseline subtraction**:

| Config | 0 g bias | ss-MAE (all 5 loads) | slope | R² |
|---|---|---|---|---|
| EKF · Cal A (free-space only) | −21.8 g | 25.1 g | 0.970 | 0.9995 |
| **EKF · Cal A+B (κ)** | −11.1 g | **11.6 g** | **0.998** | 0.9998 |
| LPF · Cal A | −9.8 g | 17.8 g | 0.912 | 0.9977 |
| **LPF · Cal A+B (κ)** | +7.0 g | **6.9 g** | 0.913 | 0.9978 |

- The κ step kills the load-proportional droop (Cal A error *grows* with load: −8 → −27 g; Cal B is
  flat: −10.5/−12.4/−13.2/−11.0 g) — **exactly the L3 contribution, now visible in the headline
  metric**, because the DOB EKF's smoothed states suppress the per-frame variance that drowned it in
  Vol I. The identifiability gap is closed from the *filter* side rather than the proxy side.
- What remains is a near-constant zero-load offset (−11 g EKF / +7 g LPF) — gravity/static-friction
  model residual, identical for Cal A and Cal B at 0 g (κ·N≡0 there). Removable by a one-time
  empty-gripper tare; the EKF·Cal B residual is almost pure offset (slope 0.998).
- Delay could **not** be measured from this data (no load step — pickup is a ~4.5 s motion;
  cross-correlation lag saturates identically for all configs). Needs a dedicated step/tap
  recording before the gate-smoothing tuning phase.

### Defaults & fallback policy (operative summary)

- `estimation_method="ekf"` everywhere a torque estimator can run; **no CasADi → automatic LPF
  fallback** (numerical differentiation) with a warning — never a dead pipeline.
- EKF noise defaults = the tuned optimum (verified mirrored in all entry points).
- η = 1.0, stall-current clamp on; static gate **on** by default (matches the shipped no-κ live
  calibration; switch `use_static_gate=false` when running κ-calibrated models).
- Volume II should consume `hpi_boxes_standard_ekf` (not `hpi_boxes_standard`) for training data.

### Files (final state)

`ekf_state_estimator.py` (DOB EKF, Jacobian floor/clamp, gate toggle) · `lpf_state_estimator.py`
(gate toggle) · `torque_estimator_processor.py` (sync stepping, EKF default, CasADi fallback) ·
`dynamics_matrices.py` (symbolic M/G/C routing, codegen, η/clamp) · `motor_parameters.py` (η, stall
constants, clamps) · `symbolic_export.py` (CodeGenerator fix) · `raw_motor_sampler.py` **deleted** ·
scripts: `hpi_ekf_tune.py`, `hpi_friction_refit.py`, `hpi_recompute_dataset_ekf.py` ·
defaults flipped in `lerobot_record/replay/teleoperate`, `rollout/context.py`, `replay_motor_bus.py`,
`benchmark_estimators.py` · dataset: `hpi_boxes_standard_ekf` (local).

### Action items

- [x] DOB EKF redesign + tuning + known-load validation (slope 0.998 w/ κ refit)
- [x] Remove RawMotorSampler; synchronous estimation everywhere
- [x] EKF default + LPF numerical fallback in all entry points; 47 dynamics tests green
- [x] Re-derive `hpi_boxes_standard` → `hpi_boxes_standard_ekf` with the new estimator
- [x] ~~Record a load **step/tap** dataset → measure detection delay~~ — **dropped (operator
      decision):** the delay question was curiosity, not a requirement. Operator's prior result
      (master's thesis): a disturbance-observer "virtual sensor" responds *faster* than a physical
      torque sensor, because the physical sensor must first sustain a mechanical deformation of
      its compliant element (then filter the gauge signal), while the DOB infers torque from the
      motor current — electrically instantaneous w.r.t. the actual torque, so essentially in phase
      with the real force. In this stack the only latency sources are the 30 Hz sampling and the
      `Q_tau_ext` tracking bandwidth (tunable); there is no compliance lag anywhere in the chain.
- [x] One-time zero-load tare (`scripts/hpi_tare_zero_load.py --apply`): **stacked** joint +
      wrench tares (mean(DLS(τ)) ≠ DLS(mean τ) — the pose-dependent Jacobian leaves a wrench
      residual after the joint tare, so both are measured from the empty-gripper recording and
      subtracted in sequence: estimator step → TCP wrench step, auto-loaded from
      `{robot_id}_tau_ext_tare.json`). Validation on the known loads (live calibration, EKF):
      0 g bias −7.0 → **−0.0 g**, 1 g −7.3 → −0.3 g, ss-MAE **15.7 → 9.0 g** (no baseline
      subtraction). Remaining error is the load-proportional droop the κ calibration removes.
      NOTE: re-run the tare whenever the friction calibration changes — it is the residual of a
      specific calibration, not a robot constant.
- [x] Install the Cal A+B (κ) calibration as the live `my_arm_001` calibration + re-tare —
      **DONE, final estimator stack validated** (amended below: ε-floor re-fit after the
      live overlay exposed standstill chatter). `scripts/hpi_fit_calibration_ab.py --apply`
      (Cal A shape fit from the 3 free-space episodes, Cal B κ fine-tune on the 5 known loads;
      κ: lift 0.54, elbow 1.09, wrist_flex 0.74; pan/gripper unidentifiable → 0; previous live
      calibration backed up as `.json.bak-<ts>`), then `hpi_tare_zero_load.py --apply` re-ran
      the stacked tare against the new calibration. The static gate now **auto-resolves**
      (`use_static_gate=None` default): OFF when the active calibration has identifiable κ
      (the gate's standstill absorption scales with load via κ·N and injects load-dependent
      bias), ON otherwise — no manual flag needed. **Final weight validation (live Cal A+B +
      auto-ungated + stacked tare, EKF, NO baseline subtraction):** 0 g −0.0 · 1 g −1.7 ·
      48 g −4.7 · 102 g −6.0 · 203 g −6.5 → **ss-MAE 3.8 g, slope 0.972, R² 0.9997**
      (vs 15.7 g pre-tare on the old calibration; vs 125–222 g for Vol I E024 L3).
- [x] **ε-floor re-fit (standstill chatter fix).** The live 5-weight Rerun overlay exposed heavy
      τ_ext chatter at quasi-static velocities: the fitted ε ≈ 0.01 rad/s makes κ·|N|·tanh(dq/ε)
      flip ±κ·|N| (±0.5–1 N·m on lift/elbow) on every near-zero velocity flicker. ε was never
      data-constrained there — both fits mask |dq| < 0.05 rad/s, so ε below the mask is pure
      extrapolation. Fix: `--epsilon_min 0.05` (default) in `hpi_fit_calibration_ab.py`, κ
      re-fit consistently (elbow 1.15, wrist_flex 0.95, wrist_roll 0.60), reinstalled + re-tared.
      6-variant sweep: gated+sharp-ε is the *means* winner (0.9 g, slope 1.001) but 3× the
      chatter; **shipped: ungated + ε≥0.05 → 0 g jerk 0.143 → 0.032 (4.5×), ss-MAE 5.2 g,
      slope 0.957** — the right trade for a policy-facing instantaneous signal.
      Same-trajectory fz decomposition (why fz isn't a flat line at m·g): the ±2.2 N instantaneous
      wander is **97% repeatable pose-dependent model error at 1 g** (corr +0.98 with the 0 g
      trace), shrinking to 12% shared at 203 g (load-dependent sag/friction + real m·a) — i.e.
      means are exact (tare), instants are model-limited. A pose-dependent tare g_err(q) could cut
      light-load fz std 2.2 → 0.4 N — **deliberately deferred** (diminishing returns for HPI use).

---

## E029 — Architecture plan: synchronized multi-scale HPI window + position/torque gating

**Date:** 2026-06-12
**Type:** planning · architecture design
**Status:** planned (no code yet — implementation begins after gripper replacement)

**Goal:** Design two architecture modules that make a policy *exploit* the HPI signal rather than
merely receive it, targeting the two Volume I failure modes directly: (A) a **synchronized
multi-scale dense HPI window + temporal encoder** for fast, action-aligned force sensing
(grasp-failure recovery, S→S transitions), and (B) a **position vs torque-history gating module**
so the policy learns to be position-driven during transit and force-driven during contact.
Round 1 targets **ACT**; Round 2 ports the winners to **π₀**; both are compared against the
**TA-VLA obs+obj** design and the **flat-concat V2** reference.

### Motivating diagnosis (operator, this session)

> *"The spacing between force samples is too big — small/fast changes aren't detected. A failed
> grasp should be detected fast: once ext_torque decays to ~0 the gripper has clearly failed and it
> should try recovery immediately. Match the HPI window to the ACT history/action window so sensing
> and action are synchronized — actions execute for 100 frames, and sensing must tell *inside* that
> window whether we failed; if it's detected after, it's useless because the action model already
> planned assuming success."*

> *"Keep the obs module — historical torque is essential — but after the position vector and the
> force/torque-history token, add a gating module that weights position vs torque-history. With a
> proper gate the model can learn position-only actions (moving S→S) vs force-dependent actions
> (wiping an S)."*

---

### Module A — Synchronized multi-scale dense HPI window + temporal encoder

**Replaces:** the subsampled-2 s window (`hpi_delta_timestamps`, uniform 10 frames) and the
flatten-MLP `HPIAdapter` (`modeling_act.py:775`).

**Design (locked: multi-scale window; 1D-CNN encoder for Phase 1):**

- **Fine branch — dense, transient detection.** Every 30 Hz frame over ~1 s (≈30 frames, stride 1).
  Captures sub-second dynamics: the τ_ext collapse on a dropped grasp, contact onset/loss.
- **Coarse branch — task-phase context.** Subsampled over ~20 s (stride ~10 → ≈60 frames). Encodes
  *where in the task* we are (which S, how long since last contact) — context for the gate and for
  S→S transitions.
- **Encoder (Phase 1 = 1D-CNN):** each branch is `(B, hpi_dim, T)` → a small Conv1d stack
  (channels e.g. 32→64→64, kernel 5, SiLU, padding "same") → adaptive-avg-pool → per-branch
  embedding; concatenate fine+coarse → `Linear → dim_model` (small-value output init, as today, so
  the token starts near-zero and leaves base dynamics intact). Produces **one** HPI token — a
  drop-in for the current append at `modeling_act.py:494`.
- **Why 1D-CNN first:** cheap, fast to train, and convolutions are exactly the operator for local
  transients (τ_ext collapse). **Phase 1b** swaps in a 2-layer **temporal transformer** (per-frame
  tokens + CLS) for the expressive comparison once the CNN baseline is established.

**Action-alignment rationale.** ACT plans `chunk_size = n_action_steps = 100` (~3.3 s) on
`n_obs_steps = 1`. The fine branch makes intra-chunk force change *visible at the next observation*;
the coarse branch spans well beyond one chunk so phase context persists across re-plans. Sensing
span is matched to (fine) and exceeds (coarse) the action horizon.

**Config additions (`configuration_act.py`):**
```
hpi_window_mode:   "multiscale"   # legacy "subsampled" retained for A0 baseline
hpi_fine_span_s:   1.0            # dense, stride 1  → ~30 frames
hpi_coarse_span_s: 20.0           # stride 10        → ~60 frames
hpi_encoder:       "cnn1d"        # Phase 1; "transformer" in Phase 1b; "mlp" = legacy
hpi_cnn_channels:  [32, 64, 64]
hpi_cnn_kernel:    5
```
`hpi_delta_timestamps` becomes the **union** of fine (every frame, −1 s→0) and coarse (every 10th,
−20 s→0) offsets, snapped to the 1/fps grid. `HpiWindowBuffer` maintains a dense 30 Hz ring buffer
of length `coarse_span·fps` and exposes both slices so train-time (dataset windows) and eval-time
(live buffer) produce identical fine/coarse stacks.

---

### Module B — Position vs torque-history gate

**Adds:** a gate between the state token and the HPI token, before they enter the encoder
(`modeling_act.py:493–501`). Keeps the obs token (force history is essential) but lets the model
*modulate* it.

**Design (locked: contact-conditioned gate for Phase 1):**

- **Gate input (Phase 1 = contact-conditioned):** a small contact feature `c` from the fine window —
  e.g. mean and last-value of the wrench-force norm ‖τ_ext‖ (a 2-D summary, computed pre-encoder
  from the raw window). Interpretable: high contact → force mode; ~zero contact → position mode.
- **Gate:** `g = σ(Linear(SiLU(Linear(c))))` ∈ (0,1), scalar (per-sample); optional `dim_model`-wide
  per-channel variant as an ablation.
- **Fusion — gated residual:** `hpi_token ← g · hpi_token`. Both tokens still appended; only the HPI
  token is scaled. At `g→0` the policy is effectively position-only (recovers clean transit / S→S
  motion and avoids the "stuck in contact" lock-in); at `g→1` it is full force-augmented (wiping).
  The gated residual preserves the small-init stability and makes the gate's effect directly
  ablatable.
- **Logged as an aux output** (`g` per step) for interpretability — we want to *verify* `g` rises
  during wiping and falls during transit / after a dropped grasp.
- **Phase 1b:** **fully-learned gate** `g = σ(MLP([state_token, hpi_token]))` ("the two states"),
  compared head-to-head against the contact-conditioned version.

**Hypotheses this tests:**
- *Tri lock-in* → with a gate, the model drives S→S motion in position mode (`g↓`) instead of
  clinging to contact force.
- *Grasp recovery* → dropped grasp → ‖τ_ext‖→0 → `g↓` → position pathway re-attempts fast, inside
  the committed chunk (the desync Module A also attacks, from the sensing side).

---

### Experiment matrix — Round 1 (ACT, `hpi_dim=9` Cartesian)

| ID  | Window            | Encoder | Gate              | Role |
|-----|-------------------|---------|-------------------|------|
| ref | flat 15D concat   | —       | —                 | Volume I best (V2) — strong reference to beat |
| A0  | subsampled 2 s    | MLP     | none              | = current `V2_obs_obj` — TA-VLA-equivalent baseline |
| A1  | multi-scale dense | 1D-CNN  | none              | Module A alone |
| A2  | subsampled 2 s    | MLP     | contact           | Module B alone (isolates the gate) |
| A3  | multi-scale dense | 1D-CNN  | contact           | A + B combined (primary candidate) |

`hpi_dim=6` τ_joint deprioritised for screening (E028: weaker than Cartesian). All else matches
E009/E027 (batch 8, 100K steps, chunk 100). **Phase 1b** adds A1′/A3′ (transformer encoder) and
A2′/A3′ (learned gate).

### Offline screening (no robot — gates which architectures reach the bench)

Each robot trial costs gripper life, so architectures are screened offline first:

1. **Grasp-failure detection latency (primary).** Build a labelled probe set from existing eval
   episodes (frames where the gripper is commanded closed but ‖τ_ext‖ collapses = "failed"). Train a
   linear probe on each adapter's HPI token; report **detection latency** (frames from true failure
   onset → probe firing) and AUROC. Directly scores the operator's core claim.
2. **HPI reconstruction L1** (`hpi_pred` aux head) on held-out episodes — does the temporal encoder
   model force better than flatten-MLP?
3. **Validation action L1/MSE** on held-out wiping episodes.
4. **Gate trace inspection (A2/A3):** correlation of `g` with ‖τ_ext‖ / contact phase — sanity that
   the gate learned the intended position/force split.

### Robot screening (after gripper swap, healthy hardware)

Reduced discriminating set: **horiz** (grasp robustness) + **tri** (gating / S→S), 2 colours
**randomised**, 2 trials, **both erasers** ≈ 16 trials/arch. Promote the screen winner to the full
36-trial × 2-eraser protocol (Phase 3).

---

### Phased plan

- **Phase 0 — Confound cleanup (prerequisite).** Replace gripper servo id=6; add colour-order
  randomisation to the eval harness; clean re-baseline of `ref` (flat V2) and `A0` on healthy
  hardware, reduced set, both erasers. Locks the reference.
- **Phase 1 — ACT, 1D-CNN + contact gate.** Implement Module A (multi-scale + 1D-CNN) and Module B
  (contact gate); offline-screen ref/A0–A3; robot-screen the winners.
- **Phase 1b — ACT, expressive variants.** Temporal-transformer encoder; fully-learned gate;
  re-screen against Phase 1 winners.
- **Phase 2 — π₀.** Port the winning module(s) into `pi0_hpi`; compare vs TA-VLA obs+obj + flat
  reference (note Volume I caveat: π₀ on SO-ARM101 had a pre-training distribution mismatch — E027;
  revisit with LoRA / reduced steps).
- **Phase 3 — Full eval.** 36 trials × 2 erasers on the best ACT and best π₀ architectures.

### Locked design decisions (this session)

- **Window:** multi-scale (fine dense ~1 s + coarse subsampled ~20 s). *(not single-scale)*
- **Encoder:** 1D-CNN for Phase 1 → temporal transformer in Phase 1b.
- **Gate:** contact-conditioned for Phase 1 → fully-learned (two-state) in Phase 1b.
- **This session:** plan only (E029); no code until the gripper is replaced.

### File-change map (for when implementation starts)

- `policies/act/configuration_act.py` — new `hpi_*` fields; multi-scale `hpi_delta_timestamps`;
  validation.
- `policies/act/modeling_act.py` — `HPIAdapter` → multi-scale 1D-CNN encoder; new `ContactGate`
  module; wire gate into token assembly (`_forward`, ~L493–501); aux `g` logging.
- `robots/so_follower/dynamics/hpi_window_buffer.py` — dense 30 Hz ring buffer of `coarse_span`
  length; expose fine + coarse slices identically at train and eval time.
- `pi0_hpi` (Phase 2) — analogous adapter + gate in the π₀ HPI module.

### Action items

- [ ] Phase 0: replace SO-ARM101 gripper servo (id=6); randomise colour order in eval harness
- [ ] Phase 0: clean re-baseline of flat V2 (`ref`) and `A0` on healthy gripper, both erasers
- [ ] Phase 1: implement Module A (multi-scale window + 1D-CNN encoder) + config + window buffer
- [ ] Phase 1: implement Module B (contact-conditioned gate) + aux `g` logging
- [ ] Phase 1: build the offline grasp-failure-detection probe set + latency/AUROC harness
- [ ] Phase 1: offline-screen ref/A0–A3 → robot-screen winners (horiz+tri, randomised, both erasers)
- [ ] Phase 1b: temporal-transformer encoder + fully-learned gate; re-screen
- [ ] Phase 2: port winner(s) to π₀; compare vs TA-VLA + flat reference
- [ ] Phase 3: full 36×2-eraser eval on best ACT + best π₀

---

<!--
## E### — Title

**Date:** YYYY-MM-DD
**Type:** architecture | training | evaluation | analysis
**Status:** planned | in-progress | completed | failed

**Goal:**

**Design / changes:**

**Results / key numbers:**

**Observations:**

**Action items:**
- [ ]
-->
