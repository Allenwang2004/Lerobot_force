#!/usr/bin/env python
"""Generate scripted pick / place demonstrations of the weight-sorting task in Isaac Sim and
record them as a LeRobot v3 dataset (front + wrist camera, 640x480, 30 fps).

One session = 4 boxes in a random stack order. Per box: a "Pick up the object" episode (rest ->
lifted), an unrecorded program move to the weighing pose, then a "Place the object in the
left/right bin" episode (weighing pose -> rest). Episodes whose box did not end up where intended
are dropped; a failed pick ends the session.

Run inside the workshop's Isaac Lab container (needs an RTX GPU), from the repo root:

    ./isaaclab.sh -p sim/scripts/generate_demos.py --headless --enable_cameras \\
        --sessions 50 --seed 0 --out_dir outputs/sim_weight_sort

Each run writes to its own directory ``<out_dir>/<timestamp>/`` with the dataset in ``dataset/``
and ``generation.json`` (arguments, seed, git commit, per-episode outcome).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--sessions", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out_dir", type=Path, default=Path("outputs/sim_weight_sort"))
parser.add_argument("--repo_id", type=str, default="local/weight_sort_sim")
parser.add_argument(
    "--stack_jitter_m", type=float, default=0.003, help="random xy offset of each stacked box"
)
parser.add_argument("--speed_jitter", type=float, default=0.15, help="random +-fraction on motion durations")
parser.add_argument("--max_sessions_failed", type=int, default=5)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

# Isaac-dependent imports only after the app is running.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from weight_sort_sim.isaac_env import WeightSortScene, make_env_cfg  # noqa: E402
from weight_sort_sim.kinematics import (  # noqa: E402
    MOTORS,
    REST_POSE_REAL,
    Kinematics,
    approach_direction,
    real_to_sim,
    sim_to_real,
)
from weight_sort_sim.layout import TaskLayout, session_schedule  # noqa: E402
from weight_sort_sim.planner import GRIPPER_CLOSED, Motion, MotionConfig, Planner  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

logger = logging.getLogger("generate_demos")

FPS = 30
CAMERAS = {"front": "camera_external_D455", "wrist": "camera_ego"}  # dataset key -> scene sensor
# orange_robot weighing pose (experiments/e033/weigh_pose_orange_robot.json), gripper commanded closed.
WEIGH_POSE_REAL = np.array([-38.37, -1.80, 63.25, -44.35, 90.77, GRIPPER_CLOSED])
PLACE_TOL_XY_M = 0.015
PLACE_TOL_Z_M = 0.008
UPRIGHT_MIN_COS = 0.95
LIFT_MIN_M = 0.03


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def features() -> dict:
    names = [f"{m}.pos" for m in MOTORS]
    out = {
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
    }
    for key in CAMERAS:
        out[f"observation.images.{key}"] = {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        }
    return out


class Recorder:
    """Executes joint-target sequences in the env, optionally writing frames to the dataset."""

    def __init__(self, env: ManagerBasedRLEnv, scene: WeightSortScene, dataset: LeRobotDataset):
        self.env = env
        self.scene = scene
        self.dataset = dataset
        self.steps_per_frame = max(1, round(1.0 / (FPS * env.step_dt)))

    def _step(self, target_real: np.ndarray) -> None:
        action = torch.tensor(real_to_sim(target_real), dtype=torch.float32, device=self.env.device)[None]
        for _ in range(self.steps_per_frame):
            self.env.step(action)

    def _frame(self, target_real: np.ndarray, task: str) -> dict:
        frame = {
            "observation.state": sim_to_real(self.scene.joints_sim()).astype(np.float32),
            "action": np.asarray(target_real, dtype=np.float32),
            "task": task,
        }
        for key, sensor in CAMERAS.items():
            rgb = self.env.scene[sensor].data.output["rgb"][0, ..., :3]
            frame[f"observation.images.{key}"] = rgb.cpu().numpy().astype(np.uint8)
        return frame

    def run(self, targets: np.ndarray, task: str | None) -> None:
        """One target per frame; with ``task`` the frames are added to the episode buffer."""
        for target in targets:
            if task is not None:
                self.dataset.add_frame(self._frame(target, task))
            self._step(target)

    def hold(self, target: np.ndarray, seconds: float) -> None:
        self.run(np.repeat(np.asarray(target)[None], int(seconds * FPS), axis=0), None)


def release_point_for(
    planner: Planner, box_target: np.ndarray, offset_tcp: np.ndarray, seed: np.ndarray
) -> np.ndarray:
    """TCP position that puts the held box's body centre at ``box_target`` (URDF frame, m).

    ``offset_tcp`` is the body centre in the TCP frame, measured after the lift. Two fixed-point
    iterations, since the TCP orientation at the release depends on where the TCP is.
    """
    cfg = planner.cfg
    p = box_target.copy()
    for _ in range(2):
        axis = approach_direction(p[:2], np.deg2rad(cfg.tilt_deg))
        q, _, _ = planner.kin.ik(p, axis, np.deg2rad(cfg.wrist_roll_deg), np.deg2rad(seed[:5]))
        p = box_target - planner.kin.fk(q)[:3, :3] @ offset_tcp
    return p


def body_centre(scene: WeightSortScene, index: int) -> tuple[np.ndarray, np.ndarray]:
    origin, z_axis = scene.box_pose_urdf(index)
    return origin + z_axis * scene.layout.box.body_height / 2, z_axis


def run_session(
    rec: Recorder,
    scene: WeightSortScene,
    planner: Planner,
    rng: np.random.Generator,
    session: int,
    log: list[dict],
) -> bool:
    lay = scene.layout
    order = [int(i) for i in rng.permutation(len(lay.masses_kg))]  # box indices, top first
    masses = [lay.masses_kg[i] for i in order]
    rec.env.reset()
    scene.set_joints_real(REST_POSE_REAL, real_to_sim)
    scene.set_stack(order, rng.uniform(-args.stack_jitter_m, args.stack_jitter_m, size=(len(order), 2)))
    rec.hold(REST_POSE_REAL, 1.0)  # let the stack settle
    q = REST_POSE_REAL.copy()
    placed: list[tuple[int, np.ndarray]] = []
    done = []  # trials whose box is already in a zone
    for trial in session_schedule(lay, masses):
        box = order[trial.index]
        planner.cfg.time_scale = 1.0 + rng.uniform(-args.speed_jitter, args.speed_jitter)
        # Pick: plan on the box as it actually rests now.
        grasp, _ = body_centre(scene, box)
        z0 = grasp[2]
        try:
            pick = planner.pick(grasp, start=q)
        except ValueError as err:  # box moved somewhere unreachable
            logger.warning("session %d trial %d: no pick plan (%s)", session, trial.index, err)
            return False
        rec.run(pick.targets, pick.task)
        lifted, _ = body_centre(scene, box)
        ok_pick = lifted[2] - z0 > LIFT_MIN_M
        jaw_real = float(sim_to_real(scene.joints_sim())[5])
        entry = {
            "session": session,
            "trial": trial.index,
            "box": box,
            "mass_kg": trial.mass_kg,
            "side": trial.side,
            "pick_ok": bool(ok_pick),
            "lift_m": float(lifted[2] - z0),
            "jaw_holding_real": jaw_real,
        }
        if not ok_pick:
            rec.dataset.clear_episode_buffer()
            entry["place_ok"] = None
            log.append(entry)
            logger.warning(
                "session %d trial %d: pick failed (lift %.3f m)", session, trial.index, entry["lift_m"]
            )
            return False
        rec.dataset.save_episode()
        # Program part, not recorded: to the weighing pose, hold (weighing is not simulated).
        tcp = scene.tcp_urdf()
        offset_tcp = tcp[:3, :3].T @ (lifted - tcp[:3, 3])
        to_weigh = planner.program_move(pick.targets[-1], WEIGH_POSE_REAL)
        rec.run(to_weigh.targets, None)
        rec.hold(WEIGH_POSE_REAL, 1.0)
        # Place.
        target = lay.zone_place_point(trial.side, trial.n_already_in_zone)
        release = release_point_for(planner, target, offset_tcp, WEIGH_POSE_REAL)
        try:
            # Lift over the remaining stack and both zones before crossing to the target zone.
            in_zone = {side: sum(1 for t in done if t.side == side) for side in ("left", "right")}
            place: Motion = planner.place(
                release,
                start=WEIGH_POSE_REAL,
                task=f"Place the object in the {trial.side} bin",
                clear_z=lay.clear_tcp_z(trial.n_left_in_stack - 1, in_zone),
            )
        except ValueError as err:
            logger.warning("session %d trial %d: no place plan (%s)", session, trial.index, err)
            entry["place_ok"] = None
            log.append(entry)
            return False
        rec.run(place.targets, place.task)
        rec.hold(REST_POSE_REAL, 0.5)
        placed.append((box, target))
        done.append(trial)
        errors = []
        for b, tgt in placed:
            c, z_axis = body_centre(scene, b)
            errors.append(
                (float(np.linalg.norm(c[:2] - tgt[:2])), float(abs(c[2] - tgt[2])), float(z_axis[2]))
            )
        ok_place = all(
            exy < PLACE_TOL_XY_M and ez < PLACE_TOL_Z_M and cz > UPRIGHT_MIN_COS for exy, ez, cz in errors
        )
        entry.update(
            {
                "place_ok": bool(ok_place),
                "place_err_xy_m": errors[-1][0],
                "place_err_z_m": errors[-1][1],
                "zone_boxes_ok": [bool(e[0] < PLACE_TOL_XY_M and e[1] < PLACE_TOL_Z_M) for e in errors],
            }
        )
        log.append(entry)
        if not ok_place:
            rec.dataset.clear_episode_buffer()
            logger.warning("session %d trial %d: place failed %s", session, trial.index, errors)
            return False
        rec.dataset.save_episode()
        q = REST_POSE_REAL.copy()
        logger.info(
            "session %d trial %d: %s g -> %s ok",
            session,
            trial.index,
            round(trial.mass_kg * 1000),
            trial.side,
        )
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    run_dir = args.out_dir / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    layout = TaskLayout()
    env_cfg = make_env_cfg(layout, run_dir / "assets")
    env_cfg.seed = args.seed
    env = ManagerBasedRLEnv(cfg=env_cfg)
    env.reset()
    kin = Kinematics("usd")
    scene = WeightSortScene(env, layout, kin)
    surface = scene.surface_z_urdf()
    logger.info(
        "Table (mat top) in URDF base frame: z = %.4f m (layout default %.4f)", surface, layout.table_z
    )
    scene.layout = dataclasses.replace(layout, table_z=surface)
    planner = Planner(kin, MotionConfig(fps=FPS))

    dataset = LeRobotDataset.create(
        args.repo_id, FPS, features(), root=run_dir / "dataset", robot_type="so_follower", use_videos=True
    )
    rec = Recorder(env, scene, dataset)
    meta = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "seed": args.seed,
        "git_commit": git_commit(),
        "layout": dataclasses.asdict(scene.layout),
        "motion": dataclasses.asdict(planner.cfg),
        "world_from_urdf": scene.world_from_urdf.tolist(),
        "episodes": [],
    }
    failed = 0
    try:
        for s in range(args.sessions):
            if not run_session(rec, scene, planner, rng, s, meta["episodes"]):
                failed += 1
                if failed >= args.max_sessions_failed:
                    logger.error("%d failed sessions, stopping", failed)
                    break
    finally:
        dataset.finalize()
        (run_dir / "generation.json").write_text(json.dumps(meta, indent=2))
        env.close()
    logger.info("Wrote %s (%d episodes)", run_dir, dataset.meta.total_episodes)


if __name__ == "__main__":
    main()
    app.close()
