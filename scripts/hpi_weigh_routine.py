#!/usr/bin/env python
"""Scripted weighing on the SO-101 follower (docs/project/TODO_weight_sorting.md A1 + A2, validation in E033).

Only the follower is connected (no leader), so the script never fights a teleoperator.

1) Save the weigh pose once (torque OFF, guide the arm by hand, keep holding it):

    PYTHONPATH=$(pwd)/src python scripts/hpi_weigh_routine.py set_pose \\
        --robot_port /dev/ttyACM0 --robot_id orange_robot --pose_file weigh_pose_orange_robot.json

2) Measure. Every run goes to <output_dir>/<session>/<timestamp>_<label>/ and adds one row to
   <output_dir>/<session>/summary.csv. Labels with a meaning:
     empty      gripper closed on nothing; the reference every other run is compared with
     baseline   the reference item (repeat >= 2 times; 5 recommended). With heavy_ref it is the
                LIGHT reference
     heavy_ref  optional HEAVY reference item (>= 2 times). With >= 2 baseline and >= 2 heavy_ref
                runs, items are sorted at the midpoint of the two means: HEAVIER / LIGHTER, no UNSURE
     anything else is an item; with only baseline runs it is classified HEAVIER / LIGHTER / UNSURE
     (baseline mean +- n_sigma * sd)

    PYTHONPATH=$(pwd)/src python scripts/hpi_weigh_routine.py measure \\
        --robot_port /dev/ttyACM0 --robot_id orange_robot --pose_file weigh_pose_orange_robot.json \\
        --session e033_2026-12-02 --label baseline --true_mass_g 123.5 --gripper_mode close

   --gripper_mode close  open the gripper, wait for Enter while you put the item between the
                         fingers, close to --gripper_close_pos, check the gripper current
   --gripper_mode hold   keep the gripper where it is (item already held)

The estimator runs with EKF and the static gate OFF (E032); the script stops if the EKF fell
back to LPF. Re-measure `empty` at the start of every session and every ~10 runs (drift, E028).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from lerobot.robots.so_follower.dynamics.weigh_routine import (
    ARM_JOINTS,
    FEATURES,
    HEAVY_REF_LABEL,
    WeighRoutine,
    WeighRoutineConfig,
    classify_against_baseline,
    classify_two_references,
    reference_separation,
)

logger = logging.getLogger("hpi_weigh_routine")
MOTORS = ARM_JOINTS + ["gripper"]
SUMMARY_FIELDS = (
    ["run_id", "wall_time", "label", "true_mass_g", "pose_file"]
    + [f"{f}_{d}" for f in FEATURES for d in ("up", "down")]
    + ["empty_ref_run"]
    + [f"delta_{f}_{d}" for f in FEATURES for d in ("up", "down")]
    + ["gripper_current_mean", "verdict", "z_score", "classify_feature"]
)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def make_robot(args: argparse.Namespace, keep_torque_on_exit: bool = True):
    """SO-101 follower. With ``keep_torque_on_exit`` the arm keeps holding its last pose after
    the script ends instead of dropping (the LeRobot default disables torque on disconnect)."""
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

    cfg = SOFollowerRobotConfig(port=args.robot_port, id=args.robot_id,
                                max_relative_target=args.max_relative_target_deg,
                                disable_torque_on_disconnect=not keep_torque_on_exit)
    return make_robot_from_config(cfg)


def make_observation_pipeline(robot, args: argparse.Namespace):
    """Default observation pipeline + torque estimator (EKF, static gate as requested)."""
    from lerobot.processor import make_default_processors
    from lerobot.robots.so_follower.dynamics.torque_estimator_processor import (
        TorqueEstimatorProcessorStep,
        make_so_torque_pipeline_steps,
    )

    _, _, obs_pipeline = make_default_processors()
    steps = make_so_torque_pipeline_steps(MOTORS, "so101_follower", robot.id, estimation_method="ekf",
                                          use_static_gate=args.use_static_gate)
    obs_pipeline.steps = list(obs_pipeline.steps) + steps
    est = next(s for s in steps if isinstance(s, TorqueEstimatorProcessorStep))
    if not est._initialized or est.estimation_method != "ekf":
        raise SystemExit("Torque estimator is not running the EKF (CasADi missing or init failed); "
                         "weighing results would not match E032. Fix the environment first.")
    gate = getattr(est._backend, "use_static_gate", None)
    logger.info("Estimator: EKF, static gate %s", gate)
    return obs_pipeline, {"estimation_method": est.estimation_method, "use_static_gate": gate}


def read_summary(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_summary(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


def write_csv(path: Path, columns: dict[str, np.ndarray] | list[dict]) -> None:
    with open(path, "w", newline="") as f:
        if isinstance(columns, dict):
            keys = list(columns)
            w = csv.writer(f)
            w.writerow(keys)
            w.writerows(zip(*[columns[k].tolist() for k in keys], strict=True))
        else:
            w = csv.DictWriter(f, fieldnames=list(columns[0]))
            w.writeheader()
            w.writerows(columns)


def gripper_current(robot, n: int = 15) -> float:
    return float(np.mean([robot.get_observation()["gripper.current_raw"] for _ in range(n)]))


def cmd_set_pose(args: argparse.Namespace) -> None:
    robot = make_robot(args)
    robot.connect()
    try:
        robot.bus.disable_torque()
        input("Torque is OFF. Hold the arm, guide it to the weigh pose (TCP free to move "
              f"{WeighRoutineConfig.stroke_height_m * 100:.0f}+ cm straight up), keep holding, then press Enter... ")
        obs = robot.get_observation()
        pose = {m: float(obs[f"{m}.pos"]) for m in MOTORS}
    finally:
        robot.disconnect()
    path = Path(args.pose_file)
    if path.exists() and not args.overwrite:
        raise SystemExit(f"{path} exists; pass --overwrite to replace it")
    path.write_text(json.dumps({"robot_id": args.robot_id, "saved": datetime.now().isoformat(),
                                "joints_deg": pose}, indent=2))
    logger.info("Saved weigh pose to %s: %s", path, {k: round(v, 1) for k, v in pose.items()})


def cmd_measure(args: argparse.Namespace) -> None:
    from lerobot.robots.so_follower.dynamics.offline_recompute import build_pinocchio_context

    pose_doc = json.loads(Path(args.pose_file).read_text())
    if pose_doc.get("robot_id") != args.robot_id:
        raise SystemExit(f"Pose file was saved for robot_id={pose_doc.get('robot_id')!r}, not {args.robot_id!r}")
    q_pose = np.array([pose_doc["joints_deg"][m] for m in MOTORS], dtype=float)

    cfg = WeighRoutineConfig(stroke_height_m=args.stroke_height_m, stroke_duration_s=args.stroke_duration_s,
                             n_strokes=args.n_strokes, hold_s=args.hold_s, edge_s=args.edge_s,
                             warmup_s=args.warmup_s, approach_speed_deg_s=args.approach_speed_deg_s)
    session_dir = Path(args.output_dir) / args.session
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.label}"
    run_dir = session_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    robot = make_robot(args)
    robot.connect()
    try:
        obs_pipeline, est_info = make_observation_pipeline(robot, args)
        routine = WeighRoutine(robot, obs_pipeline, build_pinocchio_context("so101_follower"), cfg)

        # Arrive at the weigh pose with the elbow coming from a larger angle, like every weighing
        # (WeighRoutineConfig.elbow_approach_from_deg): the still elbow's reading depends on it.
        if args.gripper_mode == "close":
            q_open = q_pose.copy()
            q_open[5] = args.gripper_open_pos
            routine.approach(q_open)
            prompt = "empty: nothing between the fingers" if args.label == "empty" else "put the item between the fingers"
            input(f"[{args.label}] {prompt}, then press Enter to close the gripper... ")
            q_pose[5] = args.gripper_close_pos
            routine.move_to(q_pose)  # the arm is already there: only the gripper closes
        else:
            q_pose[5] = routine.current_positions()[5]
            routine.approach(q_pose)

        grip_cur = gripper_current(robot)
        squeezing = grip_cur > args.holding_min_gripper_current
        logger.info("gripper.current_raw %.1f (holding threshold %.0f)", grip_cur, args.holding_min_gripper_current)
        if args.label != "empty" and not squeezing:
            raise SystemExit("Gripper is not squeezing anything; check the item / --gripper_close_pos")
        if args.label == "empty" and squeezing:
            logger.warning("Empty run but the gripper current is high (fingers pressing on each other?)")

        result = routine.run(q_pose)

        if args.release:
            q_rel = q_pose.copy()
            q_rel[5] = args.gripper_open_pos
            routine.move_to(q_rel)
    finally:
        robot.disconnect()

    # ---- save the run --------------------------------------------------------
    write_csv(run_dir / "frames.csv", result.frames)
    write_csv(run_dir / "strokes.csv", result.strokes)
    (run_dir / "config.json").write_text(json.dumps({
        "args": vars(args), "routine": cfg.__dict__, "estimator": est_info,
        "git_commit": git_commit(), "pose_deg": dict(zip(MOTORS, q_pose.tolist(), strict=True)),
    }, indent=2, default=str))

    row = {"run_id": run_id, "wall_time": datetime.now().isoformat(timespec="seconds"), "label": args.label,
           "true_mass_g": args.true_mass_g if args.true_mass_g is not None else "", "pose_file": args.pose_file,
           "gripper_current_mean": round(grip_cur, 2), **{k: round(v, 4) for k, v in result.means.items()}}

    logger.info("Stroke means (N):")
    for s in result.strokes:
        logger.info("  stroke %d %-4s n=%3d  %s", s["stroke"], s["direction"], s["n_frames"],
                    "  ".join(f"{f} {s[f]:+.3f}" for f in FEATURES))

    # ---- compare with the session's latest empty run and the baseline runs ------
    summary_path = session_dir / "summary.csv"
    history = read_summary(summary_path)
    empties = [r for r in history if r["label"] == "empty"]
    if args.label != "empty" and empties:
        ref = empties[-1]
        row["empty_ref_run"] = ref["run_id"]
        for k in result.means:
            row[f"delta_{k}"] = round(result.means[k] - float(ref[k]), 4)
        logger.info("Loaded - empty (%s): %s", ref["run_id"],
                    "  ".join(f"{k} {row[f'delta_{k}']:+.3f}" for k in result.means))
        key = f"delta_{args.classify_feature}_up"
        baseline = [float(r[key]) for r in history if r["label"] == "baseline" and r.get(key, "") != ""]
        heavy = [float(r[key]) for r in history if r["label"] == HEAVY_REF_LABEL and r.get(key, "") != ""]
        is_reference = args.label in ("baseline", HEAVY_REF_LABEL)
        # Reference runs: report how far apart the two references are once both have >= 2 runs.
        light_now = baseline + ([row[key]] if args.label == "baseline" else [])
        heavy_now = heavy + ([row[key]] if args.label == HEAVY_REF_LABEL else [])
        if len(light_now) >= 2 and len(heavy_now) >= 2:
            sep = reference_separation(light_now, heavy_now)
            logger.info("References on %s: light %+.3f N (n=%d), heavy %+.3f N (n=%d), threshold %+.3f N, "
                        "pooled sd %.3f N, separation %.1f sd", key, sep["light_mean"], len(light_now),
                        sep["heavy_mean"], len(heavy_now), sep["threshold"], sep["pooled_sd"], sep["separation_sd"])
        if not is_reference and len(baseline) >= 2 and len(heavy) >= 2:
            v = classify_two_references(row[key], baseline, heavy)
            row.update(verdict=v.label, z_score=round(v.z_score, 2), classify_feature=key)
            logger.info("VERDICT: %s  (%+.1f pooled sd from the midpoint on %s)", v.label, v.z_score, key)
        elif not is_reference and len(baseline) >= 2:
            v = classify_against_baseline(row[key], baseline, args.n_sigma)
            row.update(verdict=v.label, z_score=round(v.z_score, 2), classify_feature=key)
            logger.info("VERDICT: %s  (%+.1f baseline sd on %s, %d baseline runs)", v.label, v.z_score, key,
                        len(baseline))
        elif not is_reference:
            logger.info("No verdict: need >= 2 baseline runs in this session (have %d)", len(baseline))
    elif args.label != "empty":
        logger.warning("No empty run in session %s yet; record --label empty first", args.session)

    append_summary(summary_path, row)
    logger.info("Saved %s and appended to %s", run_dir, summary_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def robot_args(sp):
        sp.add_argument("--robot_port", required=True)
        sp.add_argument("--robot_id", required=True)
        sp.add_argument("--pose_file", required=True)
        sp.add_argument("--max_relative_target_deg", type=float, default=10.0,
                        help="per-step joint target clamp (safety)")

    sp = sub.add_parser("set_pose", help="save the weigh pose by guiding the arm by hand")
    robot_args(sp)
    sp.add_argument("--overwrite", action="store_true")
    sp.set_defaults(func=cmd_set_pose)

    d = WeighRoutineConfig()
    sp = sub.add_parser("measure", help="run the weighing motion once")
    robot_args(sp)
    sp.add_argument("--session", required=True, help="runs compared with each other share a session")
    sp.add_argument("--label", required=True, help="empty | baseline | any item name")
    sp.add_argument("--true_mass_g", type=float, default=None, help="kitchen-scale mass, logged only")
    sp.add_argument("--output_dir", default="outputs/weigh_routine")
    sp.add_argument("--gripper_mode", choices=["close", "hold"], default="close")
    sp.add_argument("--gripper_open_pos", type=float, default=60.0)
    sp.add_argument("--gripper_close_pos", type=float, default=0.0,
                    help="commanded gripper target; the item stops the fingers before it")
    sp.add_argument("--holding_min_gripper_current", type=float, default=10.0,
                    help="E032: idle 0-5, squeezing an item 18-28")
    sp.add_argument("--release", action=argparse.BooleanOptionalAction, default=True,
                    help="open the gripper after the run (E025: do not squeeze for long)")
    sp.add_argument("--use_static_gate", action=argparse.BooleanOptionalAction, default=False)
    sp.add_argument("--classify_feature", choices=list(FEATURES), default="fz_slef")
    sp.add_argument("--n_sigma", type=float, default=2.0)
    sp.add_argument("--stroke_height_m", type=float, default=d.stroke_height_m)
    sp.add_argument("--stroke_duration_s", type=float, default=d.stroke_duration_s)
    sp.add_argument("--n_strokes", type=int, default=d.n_strokes)
    sp.add_argument("--hold_s", type=float, default=d.hold_s)
    sp.add_argument("--edge_s", type=float, default=d.edge_s)
    sp.add_argument("--warmup_s", type=float, default=d.warmup_s, help="still at the weigh pose before the first stroke")
    sp.add_argument("--approach_speed_deg_s", type=float, default=d.approach_speed_deg_s)
    sp.set_defaults(func=cmd_measure)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
