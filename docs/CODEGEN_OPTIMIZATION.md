# CasADi Code-Generation Optimization for SO Arm Dynamics

## Summary

The dynamics computation (G + C + M) can be accelerated **4.8×** by compiling
CasADi symbolic functions to native C shared libraries and loading them with
`casadi.external()`.  This document is a self-contained implementation spec.

---

## Benchmark (SO101, 6-DOF, RTX 3080 Ti host, 2026-05)

| Path | µs / frame | vs numerical |
|------|-----------|-------------|
| Numerical Pinocchio (`use_symbolic=False`) | 30.7 µs | 1× (baseline) |
| CasADi DM path (`use_symbolic=True`) | 30.8 µs | ≈ same (overhead cancels gain) |
| **Code-gen C + `casadi.external()`** | **6.4 µs** | **4.8× faster** |

At 30 Hz the saving is ~23 µs/frame (unmeasurable in wall-clock).  
At 200 Hz (planned high-rate motor-read thread) it saves ~4.8 ms/s of CPU —
still not the bottleneck (serial bus reads dominate), but it becomes relevant
for embedded deployment or if the arm gains more DOF.

---

## What Is Already in Place

| File | What it does |
|------|-------------|
| `symbolic_dynamics.py` — `SymbolicDynamicsCompiler` | Builds CasADi symbolic graphs for G, C, M, B; exposes `get_raw_casadi_functions()` |
| `symbolic_export.py` — `SymbolicDynamicsExporter.export_c_code()` | Calls `fn.generate()` → writes `G.c`, `C_dq.c`, `M.c` to a directory |
| `dynamics_matrices.py` — `SOArmDynamicsModel` | High-level API; currently swaps between `compute_*` (numerical) and `_compile_*_symbolic()` (CasADi DM) |

**Missing**: a load path that compiles the generated C to `.so` files and
registers `casadi.external()` wrappers as the active functions inside
`SOArmDynamicsModel`.

---

## Implementation Plan

### 1. Cache directory convention

Compiled libraries are stored per robot type so they survive restarts:

```
~/.cache/huggingface/lerobot/dynamics/{robot_type}/
    G.c          ← generated C source (re-generated if URDF changes)
    G.so         ← compiled shared library
    C_dq.c / .so
    M.c / .so
    manifest.json  ← URDF hash + casadi version; used to detect stale cache
```

Use `lerobot.robots.so_follower.dynamics.friction_calibration.build_dynamics_calibration_path`
as a reference for the cache-dir convention; just add a `codegen/` sub-path.

### 2. Add `compile_and_load_codegen()` to `SOArmDynamicsModel`

```python
def compile_and_load_codegen(self, cache_dir: Path | None = None) -> bool:
    """
    Generate C code for G, C_dq, M, compile to .so, load via casadi.external().
    Returns True on success, False if casadi/gcc not available.
    After a successful call, self.compiler._*_fn functions are replaced with
    the compiled versions and subsequent gravity()/coriolis()/inertia() calls
    use the fast path automatically.
    """
```

Internally:
1. Compute a cache key: `sha256(urdf_path.read_bytes()) + casadi.__version__`
2. If `.so` files exist and `manifest.json` matches → skip compile, go to step 4
3. Call `SymbolicDynamicsExporter(self.compiler).export_c_code(cache_dir)`  
   then `gcc -O3 -shared -fPIC -o G.so G.c` for each function  
4. `G_ext = casadi.external('G', cache_dir/'G.so')` etc.
5. Replace compiler function cache:
   ```python
   self.compiler._G_fn = lambda q: np.asarray(G_ext(ca.DM(q))).flatten()
   self.compiler._C_fn = lambda q, dq: np.asarray(C_ext(ca.DM(q), ca.DM(dq))).reshape(-1,1)
   self.compiler._M_fn = lambda q: np.asarray(M_ext(ca.DM(q))).reshape(self.compiler.nq, -1)
   ```
   (The DM round-trip here is unavoidable with `casadi.external`, but the C
   evaluation itself is ~5× faster than Pinocchio's Python dispatch, giving
   the net 4.8× improvement measured above.)

### 3. Hook into `TorqueEstimatorProcessorStep`

Add a field and wiring in `torque_estimator_processor.py`:

```python
use_codegen: bool = False   # new field, default False (safe)
```

In `_initialize()`, after `SOArmDynamicsModel` is created:

```python
if self.use_codegen:
    ok = self._dynamics_model.compile_and_load_codegen()
    if ok:
        logger.info("✅ Code-generated dynamics loaded (4.8× faster)")
    else:
        logger.warning("codegen failed — falling back to numerical Pinocchio")
```

### 4. Expose via CLI

In `lerobot_teleoperate.py` and `lerobot_record.py`, the
`TorqueEstimatorProcessorStep` is constructed inline.  Add
`use_codegen=cfg.enable_dynamics_codegen` (new bool flag, default `False`)
or just hard-code `use_codegen=False` and let users edit `_SIGNAL_CUTOFF_HZ`
style.  The simpler approach: no CLI flag — just change `use_codegen=True` in
the step constructor if you want it.

---

## Key Code Snippets

### Generate + compile (the new logic in `compile_and_load_codegen`)

```python
import hashlib, subprocess, json
import casadi as ca
from lerobot.robots.so_follower.dynamics.symbolic_export import SymbolicDynamicsExporter

def _urdf_hash(urdf_path: Path) -> str:
    return hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest()[:16]

def _manifest_is_valid(manifest_path: Path, urdf_path: Path) -> bool:
    if not manifest_path.exists():
        return False
    m = json.loads(manifest_path.read_text())
    return (m.get("urdf_hash") == _urdf_hash(urdf_path)
            and m.get("casadi_version") == ca.__version__)
```

### Compile step

```python
for name in ["G", "C_dq", "M"]:
    src = cache_dir / f"{name}.c"
    so  = cache_dir / f"{name}.so"
    result = subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", "-o", str(so), str(src)],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"gcc failed for {name}: {result.stderr.decode()}")
```

### Load step

```python
G_ext  = ca.external("G",    str(cache_dir / "G.so"))
C_ext  = ca.external("C_dq", str(cache_dir / "C_dq.so"))
M_ext  = ca.external("M",    str(cache_dir / "M.so"))
```

---

## Prerequisites

| Package | Check |
|---------|-------|
| `casadi` ≥ 3.6 | `python -c "import casadi; print(casadi.__version__)"` |
| `pinocchio.casadi` bindings | `python -c "import pinocchio.casadi"` |
| `gcc` | `which gcc` |

`casadi` is already optional in this codebase (guarded by `try/except ImportError`).
`gcc` is standard on any Linux dev machine.

---

## Testing

```python
# Quick smoke test (run from repo root with lerobot env active)
from pathlib import Path
import numpy as np
from lerobot.robots.so_follower.dynamics.dynamics_matrices import SOArmDynamicsModel

urdf = Path("src/lerobot/robots/so_follower/SOARM101/SO101/so101_new_calib.urdf")
q  = np.zeros(6)
dq = np.array([0.1] * 6)

# Numerical reference
m_num = SOArmDynamicsModel(urdf, robot_type="so101_follower", use_symbolic=False)
G_ref = m_num.gravity(q)
C_ref = m_num.coriolis(q, dq)

# Code-gen path
m_cg = SOArmDynamicsModel(urdf, robot_type="so101_follower", use_symbolic=True)
m_cg.compile_and_load_codegen()
G_cg = m_cg.gravity(q)
C_cg = m_cg.coriolis(q, dq)

np.testing.assert_allclose(G_cg, G_ref, rtol=1e-5, err_msg="G mismatch")
np.testing.assert_allclose(C_cg.flatten(), C_ref.flatten(), rtol=1e-5, err_msg="C mismatch")
print("✅ codegen outputs match numerical reference")
```

---

## Decision Log

- **Why not pure ctypes with raw buffer pointers?**  
  CasADi's generated C uses an internal ABI (`const double** arg, double** res,
  int* iw, double* w`) that requires work-buffer allocation.  `casadi.external()`
  handles this automatically; rolling our own ctypes wrapper is brittle and saves
  negligible additional time vs `casadi.external()`.

- **Why DM objects are still used even with codegen?**  
  `casadi.external()` still takes and returns `casadi.DM`.  The speedup comes
  from skipping Pinocchio's Python dispatch and finite-difference loops, not
  from eliminating DM entirely.  A pure ctypes path (calling the ABI directly)
  would save another ~2 µs but requires non-trivial work-buffer management.

- **Why is this not implemented yet?**  
  At 30 Hz the gain is 23 µs/frame — below measurement noise in the serial-bus-
  dominated loop (15–20 ms/frame).  Implement when the 200 Hz background motor-
  read thread lands, or when targeting embedded deployment.
