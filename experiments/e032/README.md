# E032 — Payload visibility on orange_robot

Data and figures for `docs/project/EXPERIMENT_JOURNAL.md` E032 (2026-11-30, SO-101 follower `orange_robot`
on Jetson Thor, EKF estimator, `--use_static_gate=false`, item 123.5 g).

## Datasets (LeRobot v3 format, no video, 30 Hz, 1 episode each)

| Dataset | Protocol | Used for |
|---|---|---|
| `datasets/pick_test` | pick, lift and hold still | static weighing — payload not observable |
| `datasets/weigh_test` | pick, slow up/down strokes (first try) | moving weighing — 3/3 picks, 396 g |
| `datasets/weigh_test2` | pick, slow up/down strokes, 5 cycles | moving weighing — 5/5 picks, 287 g |

`observation.state` holds the joint positions/currents plus every estimator output
(`*.estimated/tau_ext`, `*.model/*`, `tcp/wrench/*`, `tcp/wrench_local/*`, `tcp/press_force`).

## Figures

- `figures/pick_test/` — `scripts/hpi_count_picks.py` (still stretches)
- `figures/weigh_test/`, `figures/weigh_test2/` — `scripts/hpi_weigh_while_moving.py`

## Reproduce

```bash
python scripts/hpi_count_picks.py \
  --dataset_repo_id local/pick_test --dataset_root experiments/e032/datasets/pick_test

python scripts/hpi_weigh_while_moving.py \
  --dataset_repo_id local/weigh_test2 --dataset_root experiments/e032/datasets/weigh_test2 \
  --holding_gripper_range 25 40 --true_mass_g 123.5
```

`.gitignore` ignores every `data/` directory; the rule `!experiments/*/datasets/*/data/`
re-includes the LeRobot `data/` folders here. Keep only small datasets in the repo; larger
recordings (with video) belong on the Hugging Face Hub.
