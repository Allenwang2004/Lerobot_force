I'll create a short plan for the report, then scan the key dynamics files to ground the write-up.

Created 6 todos

Now I'll read the key dynamics source files to extract exact details and APIs.Reading the files at their absolute paths next.

Read [](file:///home/ecappiell/Documents/dev/lerobot-1/src/lerobot/robots/so_follower/dynamics/lpf_state_estimator.py)

Read [](file:///home/ecappiell/Documents/dev/lerobot-1/src/lerobot/robots/so_follower/dynamics/ekf_state_estimator.py)

Read [](file:///home/ecappiell/Documents/dev/lerobot-1/src/lerobot/robots/so_follower/dynamics/torque_estimator_processor.py)

I'll open the dynamics matrix implementation to cite exact function names and conventions.

Read [](file:///home/ecappiell/Documents/dev/lerobot-1/src/lerobot/robots/so_follower/dynamics/dynamics_matrices.py)

Marking code inspection done and moving to writing estimator summaries.

Starting: *Summarize estimator algorithms (LPF, EKF, symbolic inv dynamics)* (2/6)

I'll open the low-level filter helpers to cite exact formulas used by the LPF pipeline.

Read [](file:///home/ecappiell/Documents/dev/lerobot-1/src/lerobot/robots/so_follower/dynamics/signal_filters.py)

I'll open the friction calibration module to document friction models and calibration outputs.

Read [](file:///home/ecappiell/Documents/dev/lerobot-1/src/lerobot/robots/so_follower/dynamics/friction_calibration.py)

I'll open the motor parameter utilities to cite current-to-torque constants and sign heuristics.

Read [](file:///home/ecappiell/Documents/dev/lerobot-1/src/lerobot/robots/so_follower/dynamics/motor_parameters.py)

Marking the estimator-summary step done and moving to writing mathematical derivations.

Starting: *Derive mathematically grounded estimator equations* (3/6)

**Plan:** I created a short task list and inspected the dynamics code; next I wrote a mathematically grounded report and data-pipeline description.

**Progress update:** Code inspection complete (see referenced files). Now the detailed, math-grounded report follows.

**Report: Dynamics-based External Joint-Torque Estimation (detailed, mathematically grounded)**

**Overview**
- Goal: estimate external joint torques τ_ext ∈ R^n for the SO arm from onboard sensors (positions, raw currents, load register), by combining rigid-body inverse dynamics, motor current conversion, friction models, and two estimator backends: a simple LPF pipeline and a symbolic EKF. Implementation referenced in torque_estimator_processor.py.
- Two operational modes:
  - `lpf`: lightweight, no CasADi, complementary + EMA + inverse-dynamics residual (fast, robust).
  - `ekf`: symbolic Jacobians (CasADi) + per-joint 3-state EKF (higher accuracy, variance estimates).

**Key code modules**
- Dynamics API & inverse dynamics: dynamics_matrices.py
- LPF estimator: lpf_state_estimator.py
- EKF estimator: ekf_state_estimator.py
- Processor step + pipeline wiring: torque_estimator_processor.py
- Signal filters & complementary filter: signal_filters.py
- Friction calibration / models: friction_calibration.py
- Motor constants & sign heuristics: motor_parameters.py

**Notation**
- q(t) ∈ R^n: joint positions (rad)
- q̇(t), q̈(t): joint velocities and accelerations
- M(q) ∈ R^{n×n}: inertia matrix
- G(q) ∈ R^n: gravity vector
- C(q, q̇)·q̇ ∈ R^n: Coriolis/centrifugal term (the code returns C_dq = C(q,q̇)·q̇)
- τ_motor ∈ R^n: joint torques produced by motors (from currents)
- τ_fric ∈ R^n: friction torque (per friction model)
- τ_ext ∈ R^n: external joint torques to estimate
- Kt, gear ratios: motor constants in motor_parameters.py

All referenced functions obey these conventions (see `SOArmDynamicsModel` API in dynamics_matrices.py).

**Rigid-body model used**
- The inverse dynamics computed by the dynamics model uses:
$$
\tau_{model} = M(q)\,\ddot q + C(q,\dot q)\,\dot q + G(q)
$$
With the code's convention, `coriolis(q,dq)` returns $C(q,\dot q)\dot q$ and `inertia(q)` returns $M(q)$; see [SOArmDynamicsModel.inverse_dynamics](src/lerobot/robots/so_follower/dynamics/dynamics_matrices.py).

**Motor current → motor torque**
- Raw current ADC → mA: multiply by `STS3215_CURRENT_RAW_TO_mA`.
- Torque magnitude (unsigned) per joint: code uses
$$
\tau_{\text{mag},i} = i_{A,i} \cdot K_t \cdot \frac{1}{r_i}
$$
where $K_t = \text{STS3215\_TORQUE\_CONSTANT\_mNm\_PER\_A}$ and $r_i$ is the gear ratio for joint i (`compute_torque_from_current` in dynamics_matrices.py and constants in motor_parameters.py).
- Sign inference: `infer_motor_torque_sign(load_raw, dq, n)` — primary source is `load_raw` register (negated to get motor direction), fallback to velocity sign, final zero entries set to 0.0 (see motor_parameters.py). This sign handling is critical: passing a pre-signed current when sign==0 would incorrectly zero-out torque during holds; the processor therefore passes unsigned `current_raw` to the backend (see comment in `torque_estimator_processor.observation`).

**Friction modeling**
- Friction families supported: Coulomb+viscous and Stribeck variants, with optional load dependence (Model A / Model B / Model C aliases) — calibration plumbing in friction_calibration.py.
- Active friction torque evaluation is delegated to the compiler via `SOArmDynamicsModel.friction_torque(dq, N=None)`, which calls either `compute_B(dq)` or `compute_B_load_dep(dq,N)` for load-aware models (see dynamics_matrices.py). Typical model structure (documented in motor_parameters.py defaults) is:
$$
\tau_{fric}(\dot q) \approx -\big( B \dot q + F_c \tanh(\dot q / \epsilon) \big)
$$
extended per Stribeck and load coupling when configured.

---

**LPF Backend (implementation + math)** — see lpf_state_estimator.py

Pipeline summary:
1. Complementary velocity filter combining hardware velocity register and finite-difference velocity.
2. EMA / moving-average low-pass filtering on velocity and motor current.
3. Finite-difference acceleration from filtered velocity, optionally smoothed.
4. Compute model terms M(q), G(q), C(q,q̇) via the dynamics model.
5. Compute friction torque τ_fric using calibrated model.
6. Convert current → signed τ_motor using motor constants and sign heuristics.
7. External torque estimate:
$$
\hat \tau_{ext} = \tau_{motor} - \underbrace{\big(M(q)\,\ddot q_{fd} + C(q,\hat{\dot q}) + G(q) + \tau_{fric}(\hat{\dot q},N)\big)}_{\tau_{model}}
$$
— implemented as `tau_ext = tau_motor - tau_model`.

Key filter formulas (exact from code):
- Complementary filter step (per joint):
$$
\text{rc} = \frac{1}{2\pi f_c},\qquad \alpha = \frac{\text{rc}}{\text{rc} + \Delta t}
$$
$$
\text{comp\_vel}_{k+1} = \alpha \, (\text{state} + \Delta_{\text{hw}}) + (1-\alpha) \, v_{fd}
$$
(see `complementary_filter_update` in signal_filters.py).

- EMA / Moving-average: `SignalFilter` (alias to MovingAverageFilter by default) or EMA implemented with
$$
\alpha = \frac{\Delta t}{rc + \Delta t},\quad rc = \frac{1}{2\pi f_c}
$$
(see `EMAFilter.step` and `MovingAverageFilter` in signal_filters.py).

Design rationale and limitations:
- LPF is simple: residual method (motor torque minus modeled torques) — fast, no symbolic Jacobian or CasADi.
- No variance estimate (tau_var returned zeros).
- Sensitive to model mismatch (inertia/friction errors) and to sign errors in motor torque conversion; robust sign logic and friction calibration mitigate this.
- Default cutoffs: velocity/current 15 Hz, accel 10 Hz (module-level constants in lpf_state_estimator.py).

**EKF Backend (implementation + math)** — see ekf_state_estimator.py

State definition (per-joint compact 3-state):
$$
x_i = \begin{bmatrix} q_i \\ \dot q_i \\ \tau_{ext,i} \end{bmatrix}
$$

Predict step (JointEKF.predict) uses an acceleration model where the measured motor torque and modeled coupling determine an input acceleration; the code uses:

- Let M_{ii} be diagonal inertia term for joint i, coupling = τ_gravity + τ_coriolis, τ_f = τ_friction. Compute
$$
\text{ddq\_input} = \frac{\tau_{motor,i} - \text{coupling}_i - \tau_{f,i}}{M_{ii}}
$$
and the effective acceleration used in prediction is
$$
\ddot q = \text{ddq\_input} - \frac{\tau_{ext,i}}{M_{ii}}
$$
so the external torque reduces acceleration (force-balance).

Discrete-time transition (with dt):
$$
q_{k+1} = q_k + \dot q_k \, dt + \tfrac{1}{2}\,\ddot q \, dt^2
$$
$$
\dot q_{k+1} = \dot q_k + \ddot q \, dt
$$
$$
\tau_{ext,k+1} = \tau_{ext,k} \quad \text{(random walk)}
$$

Linearized Jacobian F (exact as computed in code):
$$
F =
\begin{bmatrix}
1 & dt & -\tfrac{1}{2} \tfrac{dt^2}{M_{ii}} \\
-\tfrac{dt}{M_{ii}} \, \dfrac{dG}{dq_i} &
1 - \tfrac{dt}{M_{ii}}\big( \tfrac{d\tau_f}{d\dot q_i} + \tfrac{\partial C}{\partial \dot q_i}\big) & -\tfrac{dt}{M_{ii}} \\
0 & 0 & 1
\end{bmatrix}
$$
(identical to `F` computed in `JointEKF.predict`).

Measurement model:
- Measurements z contain q_meas and optional dq_hw:
  - With velocity measurement: z = [q_meas; dq_hw], H = [[1,0,0]; [0,1,0]]
  - Otherwise z = [q_meas], H = [1,0,0].

Noise & tuning:
- EKF uses diagonal process noise Q = diag([Q_q, Q_dq, Q_tau_ext]) and measurement R per `EKFConfig`. Defaults provided in ekf_state_estimator.py (e.g., Q_tau_ext ≈ 0.02). Many of these are settable via `TorqueEstimatorProcessorStep` fields and should be tuned to match sensor noise and expected τ_ext dynamics.

Symbolic Jacobians:
- The multi-joint EKF (`DisturbanceEKF`) relies on compiled Jacobians from the symbolic dynamics compiler (`SymbolicDynamicsCompiler`) to compute:
  - ∂τ_f/∂q̇ (friction Jacobian)
  - ∂G/∂q (gravity Jacobian)
  - ∂C/∂q (Coriolis Jacobian)
- These are compiled when `SOArmDynamicsModel` is created with `use_symbolic=True` (see dynamics_matrices.py).

Output:
- EKF returns `tau_ext_est` per joint and an estimated diagonal variance `P_tau_diag` (uncertainty per joint). See `EKFEstimator.step` return (`TorqueEstimate.tau_var = P_tau_diag`).

Advantages / trade-offs of EKF:
- Provides a principled probabilistic estimate and uncertainty.
- Uses full symbolic Jacobians for better linearization accuracy (requires CasADi).
- More computationally intensive and sensitive to process/noise tuning and model fidelity.

**Timing**
- The processor is executed on the control loop (~30 Hz) and steps the selected backend **synchronously** — one estimator step per new measurement. The state-smoother EKF derives its smoothness from the filter itself (analytic symbolic Coriolis + Kalman update), so no background oversampling thread is required. An earlier `RawMotorSampler` background thread (zero-order-hold re-stepping at a fast rate) was removed: it added no accuracy for the EKF and, by re-running the forward-dynamics prediction on held samples, could destabilise low-inertia joints. The processor publishes fields into the top-level `RobotObservation` namespace (e.g., `{motor}.filtered/vel_rad`, `{motor}.estimated/tau_ext`, `{motor}.model/*`) — implemented in torque_estimator_processor.py.

**Data pipeline (sensors → processing → dataset features)**
- Pipeline construction: `make_so_torque_pipeline_steps` returns a sequence:
  - `ComputeVelocity`: converts raw registers → velocities
  - `ConvertCurrentToTorque`: magnitude conversion utilities
  - `ComputeSignedCurrent`: sign inference
  - `TorqueEstimatorProcessorStep` (LPF/EKF backend, synchronous on the control loop)
  - `TCPWrenchProcessorStep` (publishes wrench channels, see `tcp_wrench_processor.py` if you need TCP-level signals)
  See the pipeline wiring in torque_estimator_processor.py.
- Feature emission: `TorqueEstimatorProcessorStep.transform_features` registers new observation features for policies/datasets:
  - `{motor}.filtered/vel_rad`, `{motor}.filtered/current`,
  - `{motor}.estimated/tau_ext`,
  - optional model terms `{motor}.model/{tau_motor,tau_gravity,tau_friction,tau_coriolis,tau_inertial,tau_model}`.
- Recording datasets:
  - The top-level recording CLI uses `make_default_processors()` (or configured processors) and aggregates pipeline features via `aggregate_pipeline_dataset_features` and `combine_feature_dicts` (see usage in lerobot_record.py).
  - When running `lerobot-record`, enable torque estimator using the CLI config flag (see `RecordConfig.enable_torque_estimator` in lerobot_record.py). Example:
```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.id=my_arm_001 \
  --dataset.repo_id=<USER>/my_dataset \
  --dataset.num_episodes=50 \
  --dataset.streaming_encoding=true \
  --display_data=true
# ensure the recorder's processor includes make_so_torque_pipeline_steps()
# or run with RecordConfig.enable_torque_estimator=True (default)
```
- Timing and units:
  - Positions are converted from degrees to radians in `TorqueEstimatorProcessorStep.observation`.
  - Velocity registers from hardware are in deg/s → converted to rad/s.
  - Currents are ADC/raw units → mA → Amps; torque constants applied as mNm/A and gear ratios handled as in `compute_torque_from_current`.

**Validation and ground-truth mapping**
- If a TCP force/torque sensor (or calibrated external weights) is available, map wrench to joint torque:
$$
\tau_{ext} = J(q)^\top \, w_{tcp}
$$
where J(q) is the manipulator Jacobian at the contact point (use same URDF frame conventions as `SOArmDynamicsModel`). Compare estimated `\hat \tau_{ext}` to J^T w to compute RMSE, bias, frequency response.
- Recommended metrics:
  - Per-joint RMSE and bias between estimated τ_ext and ground truth τ_ext_GT.
  - PSD / coherence between estimated τ_ext and wrench signals to assess bandwidth.
  - EKF-provided variance `P_{\tau}` for consistency checks (Normalized Estimation Error Squared (NEES) tests).
- Suggested bench experiments:
  - Static gravity-only hold (no external contact) — test bias and sign handling.
  - Known external torque via hanging calibrated weight at known lever arm — tests τ magnitude mapping.
  - Known TCP wrench with a 6-axis F/T sensor — measure w_tcp and compare projected joint torques via J^T.
  - Impulsive contact tests to assess estimator bandwidth (compare LPF vs EKF response and latency).
  - Ablations: friction model off vs calibrated; LPF cutoff sweep; EKF Q_tau_ext sweep.

**Parameter tuning guidance (practical)**
- LPF:
  - velocity/current cutoff (fc): 10–20 Hz default; lower increases noise rejection, increases latency.
  - accel cutoff: 5–15 Hz. Use larger values if wanting smoother ddq (but delays model inertial term).
- EKF:
  - Process noise `Q_tau_ext`: controls external torque responsiveness (default 0.02). Increase to be more reactive; decrease for smoother estimates.
  - Q_dq, R_dq: match measured hardware velocity noise (see `EKFConfig` defaults).
  - Q_tau_motor (random-walk on tau_motor): small positive to allow slow drift.
  - Validate via NEES and normalized innovation tests.

**Practical implementation notes and gotchas (from code)**
- Do NOT pass signed `current_raw_signed` into the estimator push path because when `sign==0` it would zero torque and force τ_ext to absorb gravity; code explicitly uses `current_raw` unsigned and lets the backend infer sign per-sample (`torque_estimator_processor.observation`).
- The backend steps synchronously on the control loop (one step per new measurement); `sample_hz` only sizes the LPF moving-average windows and should match the control rate.
- For EKF, ensure the dynamics model is compiled with `use_symbolic=True` so Jacobians are available; otherwise EKF is disabled and a clear error is raised (see `EKFEstimator.__init__`).

**Where to change settings (code pointers)**
- To switch backends / tune: update `TorqueEstimatorProcessorStep` construction params (defaults present at top of torque_estimator_processor.py).
- To change friction model / per-robot calibration: use friction_calibration.py helpers and the `lerobot-calibrate-so-dynamics` tool provided in the repo (see README / calibration scripts).
- To change sensor-to-torque constants: modify `STS3215_*` values in motor_parameters.py (but only do that when verifying datasheet/measurements).

**Suggested experiments and figures for RSS**
- Figure 1: block diagram (sensors → LPF/EKF → τ_ext) with timing annotations (30 Hz control loop, 100–200 Hz estimator loop).
- Figure 2: frequency response / step response comparing LPF vs EKF on an impulsive contact.
- Table: parameter sweep showing RMSE / latency vs LPF cutoff and EKF Q_tau_ext.
- Figure: per-joint time series (τ_motor, τ_model, τ_ext_est, ground truth J^T w).
- Table: ablation of friction model (no friction vs Coulomb+viscous vs Stribeck).

**Reproducible commands / dataset notes**
- Record rich dataset with torque estimator enabled (processor config will add features automatically). Recording CLI wiring in lerobot_record.py.
- Ensure `TorqueEstimatorProcessorStep` is part of the `robot_observation_processor`. Example run (adapt to your hardware):
```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_arm_001 \
  --dataset.repo_id=<USER>/so_tau_dataset \
  --dataset.num_episodes=50
# default RecordConfig.enable_torque_estimator=True will add torque pipeline steps
```

**Summary recommendations for RSS-methods section**
- Describe the physical model (M, C, G) and friction family; cite the exact equations above.
- Explain the two estimator designs:
  - LPF: residual approach (fast, deterministic filters, no symbolic Jacobian).
  - EKF: state augmentation for τ_ext with per-joint 3-state EKF using symbolic Jacobians; show F, H matrices and noise choices (as in code).
- Provide the full data pipeline and units, emphasizing sign inference guardrails (important experimental detail).
- Provide evaluation protocol (benchmarks, ground-truth mapping via J^T).
- Include tables of default parameters and ranges used in tuning (list from lpf_state_estimator.py, ekf_state_estimator.py, and torque_estimator_processor.py).

If you want, I can:
- Produce LaTeX-ready math (full KaTeX/LaTeX blocks) and a figure-ready pseudocode block for the pipeline.
- Generate suggested experiment scripts that call `lerobot-record` and postprocess datasets to compute RMSE vs a provided F/T log (automated evaluation).
- Write the Methods subsection text (1–2 pages) tailored for RSS with all equations embedded.

Do you want the LaTeX-ready Methods section and an evaluation script next?