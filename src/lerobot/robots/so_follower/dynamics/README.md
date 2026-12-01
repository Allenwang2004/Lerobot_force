# SO Arm Dynamics Module

Physics-informed external-torque estimation for SO robotic arms. Uses rigid-body dynamics (Pinocchio URDF), CasADi symbolic autodiff, and a per-joint Disturbance EKF or complementary LPF filter to produce smooth, calibrated estimates of contact/load torque at up to 100 Hz.

---

## Setup

Pinocchio and CasADi are only on conda-forge. Use the repo-root `environment.yml`:

```bash
conda env create -f environment.yml
conda activate lerobot
```

Verify:

```bash
conda run -n lerobot python -c "import pinocchio; import casadi; import lerobot; print('OK')"
```

> Do **not** use `uv sync` — a `uv.toml` at the repo root sets `managed = false` to prevent venv creation.

---

## Architecture — four modules (A → D)

```
Module A  SOArmDynamicsModel        Pinocchio rigid-body dynamics: M(q), G(q), C(q,dq)·dq, B(dq)
          SymbolicDynamicsCompiler   CasADi autodiff: compile_friction_jacobian(),
                                     compile_gravity_jacobian(), compile_coriolis_jacobian()

Module B  StaticEquilibriumGate     Schmitt-trigger static/moving classifier.
                                     EKF path: updates static flags → modulates Q_tau_ext.
                                     LPF path: also applies hard/smooth deadband to τ_ext residual.

Module C  BacklashPredictor         Feedforward impact-spike cancellation at joint engagement.
                                     Optional; disabled by default.

Module D  EKFEstimator / LPFEstimator
          EKF:  Per-joint 3-state EKF x=[q, dq, τ_ext]. Mandatory CasADi. Selected by default.
          LPF:  Complementary filter + EMA. No CasADi. Simpler fallback.
```

### Processor pipeline

`TorqueEstimatorProcessorStep` (in `torque_estimator_processor.py`) runs the above modules as a LeRobot processor step. The selected backend steps synchronously on the control loop — one estimator step per new measurement. The disturbance-observer EKF gets its smoothness from the filter itself, so no background oversampling thread is needed.

---

## Backend selection

Choose the estimator backend via `estimation_method`:

| `estimation_method` | Backend | CasADi required |
|---|---|---|
| `"ekf"` (default) | `EKFEstimator` — per-joint 3-state Kalman filter | Yes |
| `"lpf"` | `LPFEstimator` — complementary filter + EMA | No |

The two backends are mutually exclusive and produce identical output: a `TorqueEstimate` dataclass with canonical field names.

---

## Signal contract

All signals use four namespaces. Per motor `{m}`:

| Namespace | Signal key | Description |
|---|---|---|
| `raw` | `{m}.pos` | Joint position (rad) — from hardware register |
| `raw` | `{m}.vel_hw` | Hardware velocity register (rad/s) — unfiltered |
| `raw` | `{m}.current_raw` | Unsigned raw current (register units) |
| `raw` | `{m}.load_raw` | Load register (sign proxy) |
| `raw` | `{m}.current_raw_signed` | Signed current (sign from load/velocity) |
| `filtered` | `{m}.filtered/vel_rad` | Complementary + EMA filtered velocity (rad/s) |
| `filtered` | `{m}.filtered/current` | EMA-filtered signed current |
| `model` | `{m}.model/tau_motor` | Net motor torque from current (N·m) |
| `model` | `{m}.model/tau_gravity` | G(q) gravity (N·m) |
| `model` | `{m}.model/tau_friction` | B(dq) or B(dq,N) friction (N·m) |
| `model` | `{m}.model/tau_coriolis` | C(q,dq)·dq Coriolis (N·m) |
| `model` | `{m}.model/tau_inertial` | M(q)·ddq inertial (N·m) |
| `model` | `{m}.model/tau_backlash` | Backlash feedforward spike (N·m; zeros if disabled) |
| `model` | `{m}.model/tau_model` | Sum of all model terms (N·m) |
| `estimated` | `{m}.estimated/tau_ext` | External torque estimate (N·m) |
| `estimated` | `{m}.estimated/tau_var` | τ_ext posterior variance; zeros for LPF |
| `estimated` | `{m}.estimated/static` | Boolean: joint classified as static (Module B) |

### Deprecated signals — never emitted

These names were present in earlier versions and have been removed:

- `{m}.vel`, `{m}.vel_lp`, `{m}.vel_deg`, `{m}.vel_lp_deg`
- `{m}.acceleration`, `{m}.acceleration_rad`, `{m}.acceleration_deg`
- `{m}.torque_estimated`, `{m}.ekf_tau_ext`, `{m}.ekf_vel_rad`, `{m}.ekf_tau_var`
- `{m}.torque_balance_error`

---

## Signal pipeline

### EKF path (default — `estimation_method="ekf"`)

```
{motor}.pos / .vel_hw / .current_raw / .load_raw   ← raw observations at 30 Hz
        │
        ▼
TorqueEstimatorProcessorStep (synchronous, one step per control frame):
  Inputs:  pos (rad), vel_hw (rad/s), current_raw (unsigned), load_raw (sign proxy)
  Module A: M(q), G(q), C(q,dq), B(dq,N)
  Module B: StaticEquilibriumGate.update_flags() → static_mask (no deadband)
  Module C: BacklashPredictor (if enabled)
  Module D: EKFEstimator.step()  — 4-state DOB x=[q, dq, τ_motor, τ_ext]
            ├─ Predict:  M·ddq = τ_motor − coupling − friction − τ_ext;
            │            F uses ∂τ_f/∂dq, ∂g/∂q, ∂(C·dq)/∂dq, ±1/M  (all CasADi)
            └─ Update:   fuses pos + vel_hw + τ_motor(current); τ_ext inferred

  Outputs per motor (via TorqueEstimate):
    {motor}.estimated/tau_ext       ← external torque (N·m)    [VISIBLE in Rerun]
    {motor}.filtered/vel_rad        ← EKF velocity estimate (rad/s)  [VISIBLE]
    {motor}.estimated/tau_var       ← τ_ext posterior variance P[3,3]
    {motor}.model/tau_gravity       ← gravity term
    {motor}.model/tau_friction      ← friction term
    {motor}.model/tau_coriolis      ← Coriolis term
    {motor}.model/tau_inertial      ← inertial term (smooth from force balance)
    {motor}.model/tau_motor         ← motor torque  [VISIBLE]
    {motor}.model/tau_model         ← sum of model terms
    {motor}.estimated/static        ← static flag
```

### LPF path (`estimation_method="lpf"`)

```
{motor}.pos / .vel_hw / .current_raw / .load_raw
        │
        ▼
LPFEstimator.step() (no CasADi):
  ComplementaryFilter + EMA → filtered/vel_rad
  FD + EMA → ddq
  Module A: M·ddq + C·dq + G using filtered velocity
  Module B: StaticEquilibriumGate.apply() → deadband on τ_ext residual
  τ_ext = τ_motor − G − C·dq − B  after deadband

  Outputs: same TorqueEstimate fields (tau_var = zeros)
```

---

## EKF design

### State and process model

Per joint, state `x = [q, dq, τ_ext]`:

```
q[k+1]     = q[k] + dq[k]·dt + 0.5·ddq[k]·dt²
dq[k+1]    = dq[k] + ddq[k]·dt
τ_ext[k+1] = τ_ext[k]  +  w_τ        (random walk)

ddq[k] = ddq_input − τ_ext[k] / M_ii

ddq_input = (τ_m − coupling − τ_f − τ_impact) / M_ii
```

Inter-joint coupling (gravity, Coriolis, off-diagonal M) enters as a known input from Pinocchio, so the n per-joint EKFs remain independent and run in O(n).

### Smooth inertial term

Instead of noisy finite-difference acceleration, the EKF path uses force-balance inversion:

```
ddq_smooth = (τ_motor − (C·dq + g) − τ_friction − τ_backlash − τ_ext_est) / diag(M)
τ_inertial = M · ddq_smooth
```

This produces the inertial term as a model output without amplifying velocity noise.

### Linearised Jacobian F

```
F = [ 1,            dt,                        −0.5·dt²/M_ii         ]
    [ −dt/M·∂g/∂q,  1 − dt·(∂τ_f/∂dq + ∂(C·dq)/∂dq)/M,  −dt/M_ii  ]
    [ 0,            0,                         1                      ]
```

All three CasADi functions are compiled once at startup:
- `compile_friction_jacobian()` → `∂τ_f/∂dq`  (Stribeck model, diagonal)
- `compile_gravity_jacobian()` → `∂g/∂q`  (diagonal)
- `compile_coriolis_jacobian()` → `∂(C·dq)/∂dq`  (diagonal)

### Measurement model

```
z = [q_meas, dq_hw]     (when use_velocity_measurement=True, default)
```

### Noise parameters (derived from STS3215 protocol)

| Parameter | Default | Derivation |
|---|---|---|
| `R_q`   | 5.9e-7 rad² | Half-quantisation: (0.5 × 360/4095 × π/180)² |
| `R_dq`  | 0.013 (rad/s)² | Servo internal FD velocity: 1.5 units × 0.0767 rad/s/unit |
| `Q_dq`  | 0.051 (rad/s)²/step | Current noise: (5 units × Kt × N_gear / M_rep × dt)² |
| `Q_tau_motor` | 5e-3 (N·m)²/step | Random-walk rate of the motor-torque state |
| `Q_tau_ext` | 0.01 (N·m)²/step | Disturbance state: contact speed vs. smoothness trade-off |

Increase `Q_tau_ext` for faster contact detection; decrease for smoother output.
Increase `R_dq` if the velocity register is noisier than expected on your hardware.

---

## Module B — Static equilibrium gate

Schmitt trigger classifies each joint as static or moving:
- Enter **moving**: `|dq| > omega_min_high` (0.05 rad/s) **or** `|ddq| > alpha_min` (0.1 rad/s²)
- Return **static**: `|dq| < omega_min_low` (0.01 rad/s) **and** `|ddq| < alpha_min`

`omega_min_high = 0.05 rad/s` is above the STS3215 velocity-register quantisation step (~0.077 rad/s/unit), preventing chattering near standstill.

In the **EKF path**, only `update_flags()` is called — the deadband is not applied because the EKF suppresses τ_ext at standstill via `Q_tau_static_factor`. In the **LPF path**, `apply()` is called, which both updates flags and applies the hard/smooth deadband.

---

## Quick start

### Teleoperate with EKF torque estimation

```shell
conda run -n lerobot lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_arm_001 \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM1 \
    --teleop.id=leader \
    --enable_torque_estimator=True \
    --display_data=true \
    --fps=30
```

### Teleoperate with LPF (no CasADi required)

```shell
conda run -n lerobot lerobot-teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_arm_001 \
    --teleop.type=so101_leader \
    --teleop.port=/dev/ttyACM1 \
    --teleop.id=leader \
    --enable_torque_estimator=True \
    --estimation_method=lpf \
    --display_data=true
```

### Record with torque channels

```shell
conda run -n lerobot lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_arm_001 \
    --enable_torque_estimator=True \
    --dataset.repo_id=<username>/<dataset> \
    --dataset.single_task="Pick the cube" \
    --fps=30
```

### Friction calibration

```shell
conda run -n lerobot lerobot-calibrate-so-dynamics \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_arm_001 \
    --visualize=true
```

The calibration is saved to `~/.cache/huggingface/lerobot/calibration/robots/so_follower/{robot_id}_dynamics.json` and loaded automatically on subsequent runs.

---

## Rerun visualisation

The SO arm blueprint (`send_so_arm_blueprint()`) shows one `TimeSeriesView` per joint. **Visible by default:** `estimated/tau_ext`, `model/tau_motor`, `filtered/vel_rad`. All other signals (gravity, friction, Coriolis, inertial, raw, variance) are hidden but can be toggled with one click.

---

## File map

```
dynamics/
├── motor_parameters.py           Motor constants, gear ratios, torque conversion (STS3215)
├── urdf_loader.py                URDF loading with Pinocchio
├── symbolic_dynamics.py          M, G, C, B + CasADi Jacobian compilers (Module A)
├── dynamics_matrices.py          SOArmDynamicsModel high-level API
├── dynamics_types.py             TorqueEstimate canonical output dataclass
├── signal_filters.py             SignalFilter (EMA) + complementary_filter_update()
├── static_equilibrium.py         Schmitt-trigger static gate (Module B)
├── backlash.py                   Backlash impact-spike predictor (Module C)
├── lpf_state_estimator.py        LPFEstimator — complementary filter + EMA (no CasADi)
├── ekf_state_estimator.py        EKFEstimator — per-joint 3-state Kalman filter (CasADi)
├── tcp_wrench_processor.py       TCPWrenchProcessorStep — J^T pseudo-inverse wrench
├── torque_estimator_processor.py TorqueEstimatorProcessorStep (LeRobot processor)
├── friction_calibration.py       Load/save per-robot friction JSON calibration
├── calibration.py                Friction calibration sweep workflow
├── configs/
│   └── so101_new_calib.yaml
└── __init__.py
```

---

## API reference

### `SOArmDynamicsModel`

```python
model = SOArmDynamicsModel(urdf_path="...", robot_type="so101_follower")
M = model.inertia(q)        # (n, n) inertia matrix
G = model.gravity(q)        # (n,) gravity vector
C = model.coriolis(q, dq)   # (n,) Coriolis·velocity vector
```

### `TorqueEstimatorProcessorStep` (dataclass config)

Key fields:

| Field | Default | Description |
|---|---|---|
| `estimation_method` | `"ekf"` | Backend selector: `"ekf"` or `"lpf"` |
| `ekf_Q_tau_motor` | `5e-3` | τ_motor random-walk process noise (EKF disturbance observer) |
| `ekf_Q_tau_ext` | `1e-2` | τ_ext disturbance random-walk noise — contact bandwidth vs. smoothness |
| `ekf_Q_dq` | `0.051` | Velocity process noise (EKF only) |
| `omega_min_high` | `0.05` | Schmitt-trigger moving threshold (rad/s) |
| `sample_hz` | `30.0` | Control-loop rate; sizes the LPF moving-average windows |
| `emit_model_terms` | `True` | Emit per-motor model terms to observation dict |

### `LPFEstimator`

```python
estimator = LPFEstimator(
    dynamics_model=model,
    motor_names=["shoulder_pan", ...],
    robot_type="so101_follower",
    robot_id="my_arm_001",   # loads per-robot friction calibration
)
result: TorqueEstimate = estimator.step(q, dq_hw, i_motor_raw, load_raw, t)
```

### `EKFEstimator`

```python
estimator = EKFEstimator(
    dynamics_model=model,    # must have use_symbolic=True (CasADi compiled)
    motor_names=["shoulder_pan", ...],
    robot_type="so101_follower",
    robot_id="my_arm_001",
)
result: TorqueEstimate = estimator.step(q, dq_hw, i_motor_raw, load_raw, t)
```

Raises `ImportError` if `dynamics_model.use_symbolic=False` (CasADi unavailable).

### `TorqueEstimate` fields

```python
@dataclass
class TorqueEstimate:
    vel_rad:       np.ndarray   # joint velocity (rad/s)
    tau_ext:       np.ndarray   # external torque estimate (N·m)
    tau_var:       np.ndarray   # τ_ext posterior variance; zeros for LPF
    tau_motor:     np.ndarray   # signed motor torque from current (N·m)
    tau_gravity:   np.ndarray   # G(q) gravity torque (N·m)
    tau_friction:  np.ndarray   # B(dq) or B(dq,N) friction (N·m)
    tau_coriolis:  np.ndarray   # C(q,dq)·dq Coriolis term (N·m)
    tau_inertial:  np.ndarray   # M(q)·ddq inertial term (N·m)
    tau_backlash:  np.ndarray   # feedforward impact spike (N·m); zeros if disabled
    tau_model:     np.ndarray   # gravity + friction + coriolis + inertial + backlash
    static_mask:   np.ndarray   # bool per joint: True = classified as static
```

---

## Dependencies

| Package | Purpose | Required |
|---|---|---|
| pinocchio ≥ 3.0 | Rigid-body dynamics | Yes |
| casadi ≥ 3.6 | EKF Jacobians (`estimation_method="ekf"`) | Yes for EKF; not needed for LPF |
| numpy | Numerical computation | Yes |
| rerun-sdk | Live visualisation | Optional |

---

## License

Apache License 2.0 — see `LICENSE` file.
