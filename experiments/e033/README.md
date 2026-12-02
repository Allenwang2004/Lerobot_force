# E033 — Weight sorting with replayed pick/place and scripted weighing (orange_robot)

Data from 2026-12-02 on the Jetson AGX Thor, branch `groot-n1.7-force`, environment `lerobot07`
(LeRobot 0.7.1, conda-forge pinocchio 3.9.0 + casadi, torch 2.11+cu130). SO-101 follower
`orange_robot`, EKF estimator with the static gate OFF. Plan: `docs/project/TODO_weight_sorting.md`
(A3) and `docs/project/THOR_TODO.md` §7 and §10.2 (fallback A: no policy).

Only two masses were available: **30 g** (light reference, label `baseline`) and **50 g** (heavy
reference, label `heavy_ref`). Items are sorted at the midpoint of the two reference means
(`classify_two_references`); heavy goes to the **right** bin.

## Contents

| Path | What |
|---|---|
| `weigh_pose_orange_robot.json` | Weigh pose (start of the weighing strokes and of the place demos) |
| `datasets/weight_sort_replay/` | LeRobot v3 dataset, no video, 11 episodes (see below) |
| `weigh_routine/e033_20261202/` | Weighing session: `summary.csv` + one folder per run (`frames.csv`, `strokes.csv`, `config.json`) |
| `weight_sort/<timestamp>/` | Sorting runs: `config.json` (all parameters, references, commit) and `trials.csv` |

### Replay dataset episodes

| Episode | Task | Use |
|---|---|---|
| 0 | Pick up the object | stack level 1 (top) — used |
| 1 | Place the object in the left bin | not used (never released the box) |
| 2 | Place the object in the left bin | **left / light (30 g)** — used |
| 3 | Place the object in the right bin | **right / heavy (50 g)** — used |
| 4 | Pick up the object | stack level 2 — used |
| 5 | Pick up the object | stack level 3 — used |
| 6–10 | Pick up the object | stack level 4 (bottom) — **all failed** (no grasp at the end, grasp height ≈ −2.6 cm, near the table) |

### Weighing session

`summary.csv` holds 1 `empty` + 3 `baseline` (30 g) + 3 `heavy_ref` (50 g) runs, measured
alternately. A first pair (11:46) was a mistake (the items were swapped; 30 g read 0.920 N, 50 g
0.713 N) and was removed from `summary.csv`; the original is kept as
`summary.csv.bak_with_first_pair`. The run folders of that pair were already deleted.

| Feature `delta_fz_slef_up` | 30 g | 50 g |
|---|---|---|
| Runs (N) | 0.651, 0.770, 0.666 | 0.938, 0.928, 0.963 |
| Mean ± sd | 0.695 ± 0.065 | 0.943 ± 0.018 |

Threshold 0.819 N, pooled sd 0.047 N, separation 5.2 sd, no overlap, leave-one-out 6/6. The
difference 0.248 N is 1.3× the physical 0.196 N (E032 hand-driven strokes: ~2.3×). n = 3 per
mass — small.

### Sorting runs

| Run | Pick episodes | Result |
|---|---|---|
| 20261202_120227 | 0 | 1 trial: picked, HEAVIER → right |
| 20261202_122238 | 0, 4, 5 | 2 trials: HEAVIER (z = 18.0, unusually large) → right; LIGHTER → left |
| 20261202_122546, 20261202_122745 | 0, 4, 5 | stopped before a trial was written |
| 20261202_122927 | 0, 4, 5 | 1 trial: pick failed |
| 20261202_123105 | 0, 4, 5 | **3/3 picks**; HEAVIER → right, LIGHTER → left, HEAVIER → right |

The true mass was not typed at the trial prompts, so `trials.csv` cannot score the verdicts; the
operator reported the recognition as correct.

## Reproduce

```bash
python scripts/hpi_sort_by_weight_scripted.py \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \
  --strategy.weigh_session_dir=experiments/e033/weigh_routine/e033_20261202 \
  --strategy.heavy_bin=right \
  --strategy.replay_repo_id=local/weight_sort_replay \
  --strategy.replay_root=experiments/e033/datasets/weight_sort_replay \
  --strategy.pick_episodes='[0,4,5]' \
  --strategy.place_left_episode=2 --strategy.place_right_episode=3
```

The weighing session's `config.json` files name the pose file as `weigh_pose_orange_robot.json`
(relative to the repo root); copy `experiments/e033/weigh_pose_orange_robot.json` there first.
Replay only works with the boxes stacked where they were when the pick episodes were recorded.
