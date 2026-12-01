# Wiping Data Collection Protocol

**Slots into:** `priorities_plan.md` → P0B (record tonight)
**Task:** grasp eraser → wipe marker marks off a whiteboard taped flat to the table
**Setup:** board taped down (fixed) for both training and eval · fixed top + corner cams · no wrist cam
**Surface:** horizontal board → erasing = downward normal force → contact normal is the TCP wrench **z** component (clean signal)

---

## 1. Task stages (defines the metric structure)

1. **Grasp** the eraser (brief contact)
2. **Approach** the marked region, make board contact at correct height
3. **Erase** — sustained, force-regulated contact (the force-critical phase)

Multi-stage means a grasp failure censors the erasing data. **Report erasing metrics conditional on grasp success.** If grasp failures dominate during pilot demos, fall back to a pre-grasped eraser to isolate the erasing phase.

---

## 2. Variance / condition matrix

| Axis | Levels | Purpose | Force-relevant? |
|---|---|---|---|
| **Position** | 4, spanning near/far + left/right | spatial generalization; reach is the sensitive failure axis (E010) | indirectly (kinematics) |
| **Color** | 4 (black/blue/red/green) | visual diversity; prevents ink-pattern memorization | **no** (all erase similarly) |
| **Mark size/density** | layer informally across episodes (small dot → long stroke → dense scribble) | varies passes/force needed — **the** force-relevant axis | **yes** |

- 4 × 4 = 16 cells × ~3 demos = ~48 episodes ≈ your whole budget. **Do not add a formal 3rd axis** — at ~50 demos you'd starve every cell. Layer size/density variation *within* the existing cells instead.
- Spread the 4 positions across the workspace deliberately (don't cluster) — reach distance is where policies break.
- Keep marks away from the taped edges (snag / tape-peel risk).

---

## 3. Recording = demonstration quality (NOT success rate)

Every training demo is a success by construction. The thing to control here is **consistency**:

- [ ] Wipe with **deliberate, repeatable downward pressure** every demo. Don't randomly vary your own force / lift off / chatter — the policy learns your inconsistency and it muddies the force comparison.
- [ ] Screen demos with the automated coverage check (§5); discard any demo that didn't actually clear the mark.
- [ ] **Eraser ink-loading:** the eraser face loads with ink over a long session and erases worse — wipe/rotate the face periodically so late demos aren't systematically worse than early ones.
- [ ] Keep markers capped between uses (tip dry-out changes darkness → erasability + contrast).
- [ ] Keep lighting constant (matters for the coverage metric in §5).

---

## 4. Box-script → wiping-script parameter mapping

Reuse the E003 resume-session skeleton (loop over conditions). Change only:

| Param | Box value | Wiping value |
|---|---|---|
| condition loop | `weight × angle` | `position × color` |
| `--dataset.single_task` | `"Pick the box ... w:<m> ang:<a>"` | `"Pick the eraser and wipe the marks off the whiteboard pos:<id> col:<color>"` |
| `--dataset.tags` | `[..., "w:<m>", "ang:<a>", ...]` | `[..., "pos:<id>", "col:<color>", "wiping", "so101"]` |
| `--dataset.episode_time_s` | 25 | **25–35** (grasp + full erase) |
| `--dataset.reset_time_s` | 10 | **longer** — must cover wipe-clean + redraw (or manual pause-and-redraw) |
| hardware / estimator flags | — | **unchanged** (`--enable_torque_estimator=true --estimation_method=lpf`, fixed cams, 30 Hz) |
| `--dataset.root` | `.../variants/...` | `~/datasets/hpi_experiment/wiping/` |

Reset must fully clear ghost marks each episode, or the before/after diff (§5) breaks.

---

## 5. Coverage metric — automated (use for demo screening AND eval)

The fixed board + fixed top cam make this nearly free and removes operator bias:

1. Capture top-cam frame **before** (marks present) and **after** (post-erase).
2. Threshold colored-ink pixels in the marked region.
3. `coverage = (initial_ink_px − remaining_ink_px) / initial_ink_px`.

Caveat: the arm casts shadows on a horizontal board under a top cam → keep lighting diffuse/constant or the diff counts shadow as ink. Mask to the board region.

---

## 6. Eval metric hierarchy (rollout-time, fix thresholds BEFORE recording)

**Grasp stage**
- Grasp success (binary)
- Grasp orientation usable — eraser face presentable to board (binary)

**Approach**
- Board contact at correct height, no collision / no over-press (binary)

**Erasing (force-critical — report conditional on grasp success)**
- **Coverage %** (automated §5) — primary
- Passes-to-clear (efficiency; force-aware should need fewer)
- **Contact-force variance / action smoothness** from logged TCP wrench — insurance metric; a defensible signal-quality win even if coverage ties

**Overall**
- Task success = grasp OK **and** coverage ≥ threshold (fix now, e.g. 80%)

---

## 7. Eval protocol (don't repeat the E010 mistake)

- [ ] Pre-define a fixed set of eval mark layouts. Run **baseline / τ_joint / HPI on the identical layouts** — if marks differ between the baseline eval and the HPI eval, the comparison is invalid (this is the E010 `ang:top` lesson restated).
- [ ] Use **fresh-drawn** marks at eval (same distribution, not the exact training marks) so it tests the policy, not memorization.
- [ ] Confirm the rollout harness logs the **TCP wrench / action stream per trial** for the force-variance metric.
- [ ] Same taped-board condition as training (already your plan — good).

---

## 8. Pre-record checklist

- [ ] 4 positions chosen to span reach (near/far, left/right)
- [ ] Success threshold + coverage method fixed and written down
- [ ] `episode_time_s` / `reset_time_s` set for grasp+erase+redraw
- [ ] Eraser face clean; markers fresh; lighting constant
- [ ] Eraser start placement decided (fixed holder vs operator-placed within grasp distribution)
- [ ] No wrist camera mounted
- [ ] Estimator flags on; recompute HPI offline at 30 Hz / 8-5-5 Hz later (never the live 200 Hz signal)
