#!/usr/bin/env python
"""Generate scripted pick / place demonstrations of the weight-sorting task in Isaac Sim and
record them as a LeRobot v3 dataset (front + wrist camera, 640x480, 30 fps).

One session = 4 boxes in a random stack order. Per box one "Sort the object by weight" episode:
pick (rest or ready pose -> lifted), the program move to the weighing pose, the weighing strokes of
the real robot's routine, then the place (weighing pose -> ready pose of the next box, or rest).
generation.json gives each episode's segment frames, so split_full_episodes.py can cut it into
"Pick up the object" and "Place the object in the left/right bin" episodes. Episodes whose box did
not end up where intended are dropped; a failed box ends the session.

Run in the Isaac Lab 3.0 container (nvcr.io/nvidia/isaac-lab:3.0.0, needs an RTX GPU; see
sim/README.md). Isaac Lab 3.0 is headless by default; cameras are enabled below.

    /workspace/isaaclab/isaaclab.sh -p sim/scripts/generate_demos.py \\
        --workshop_dir <Sim-to-Real-SO-101-Workshop checkout> \\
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
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--sessions", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out_dir", type=Path, default=Path("outputs/sim_weight_sort"))
parser.add_argument("--repo_id", type=str, default="local/weight_sort_sim")
parser.add_argument(
    "--workshop_dir",
    type=Path,
    required=True,
    help="checkout of isaac-sim/Sim-to-Real-SO-101-Workshop (LFS pulled)",
)
parser.add_argument(
    "--stack_jitter_m",
    type=float,
    default=0.003,
    help="random xy offset of the stack (one for all boxes: the stacking grooves keep them aligned)",
)
parser.add_argument("--speed_jitter", type=float, default=0.15, help="random +-fraction on motion durations")
parser.add_argument("--max_sessions_failed", type=int, default=5)
parser.add_argument(
    "--gripper_effort_nm", type=float, default=None, help="gripper torque limit (default: isaac_env's)"
)
parser.add_argument(
    "--max_trials", type=int, default=None, help="debug: stop each session after this many boxes"
)
parser.add_argument(
    "--first_trial",
    type=int,
    default=0,
    help="debug: start each session at this box (0 = top); the boxes above start in their zones",
)
parser.add_argument(
    "--wrist_roll_deg",
    type=float,
    default=-90.0,  # MotionConfig.wrist_roll_deg (imported after the app launches)
    help="wrist roll during pick and place (real units); -90 puts the wrist camera mount above the jaws",
)
parser.add_argument(
    "--log_segments", action="store_true", help="log box and joints after every motion segment"
)
parser.add_argument(
    "--keep_failed", action="store_true", help="debug: save failed episodes too (never use for training)"
)
parser.add_argument(
    "--check_scene",
    action="store_true",
    help="only stack the boxes, hold the rest pose, save one frame per camera and log poses",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args, enable_cameras=True).app

# Isaac-dependent imports only after the app is running.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from weight_sort_sim.box_usda import BOX_DYNAMIC_FRICTION, BOX_STATIC_FRICTION  # noqa: E402
from weight_sort_sim.isaac_env import WeightSortScene, make_env_cfg  # noqa: E402
from weight_sort_sim.kinematics import (  # noqa: E402
    MOTORS,
    REST_POSE_SIM,
    Kinematics,
    real_to_sim,
    sim_to_real,
)
from weight_sort_sim.layout import TaskLayout, session_schedule  # noqa: E402
from weight_sort_sim.planner import GRIPPER_CLOSED, Motion, MotionConfig, Planner, WeighConfig  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

logger = logging.getLogger("generate_demos")

FPS = 30
FULL_TASK = "Sort the object by weight"  # one episode per box: pick, weighing, place (user, 2026-12-07)
WEIGH = WeighConfig()  # the real robot's weighing routine (E033)
CAMERAS = {"front": "camera_external", "wrist": "camera_ego"}  # dataset key -> scene sensor
# orange_robot weighing pose (experiments/e033/weigh_pose_orange_robot.json), gripper commanded closed.
ROBOT_ORANGE = (0.876, 0.317, 0.132)  # workshop palette (mdp/resets.py ROBOT_COLORS["orange"])
WEIGH_POSE_REAL = np.array(
    [-38.37, -1.80, 63.25, -44.35, -90.0, GRIPPER_CLOSED]
)  # E033 pose, roll turned camera-up
# After the lift (made by the jaws' contact alone) and until the release, a gripped box is attached to
# the gripper (see WeightSortScene.attach) if its body centre is this close to the TCP and both jaws
# press on it; otherwise the pick fails.
ATTACH_MAX_GAP_M = 0.045
# Normal contact force each jaw must press on the box with. 5 N (user, 2026-12-07): held boxes had
# 9-39 N per jaw; one at 2.4 N on the moving jaw fell off the stack at the place.
ATTACH_MIN_FORCE_N = 5.0
ATTACH_MIN_JAW = 20.0  # real gripper units; 44-57 on the body, about 0 closed on nothing
PLACE_TOL_XY_M = 0.015
PLACE_TOL_Z_M = 0.008
UPRIGHT_MIN_COS = 0.95
LIFT_MIN_M = 0.03


def git_commit() -> str:
    try:
        # safe.directory: in the container git runs as root on a repo owned by the host user and
        # otherwise refuses ("dubious ownership"), which recorded "unknown".
        command = ["git", "-c", f"safe.directory={REPO_ROOT}", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]
        return subprocess.check_output(command, text=True).strip()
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


def steps_per_frame(env_cfg) -> int:
    """Env steps per recorded frame (env runs at 1 / (dt * decimation) Hz)."""
    return max(1, round(1.0 / (FPS * env_cfg.sim.dt * env_cfg.decimation)))


class Recorder:
    """Executes joint-target sequences in the env, optionally writing frames to the dataset.

    The simulated position servos sag under gravity (about 1-2 deg on the elbow and wrist with the
    arm reaching out, which puts the jaw about 1 cm low). An integral term on the five arm joints
    adds the remaining tracking error back onto the command, as a teleoperator does by watching the
    follower: the command sent, and recorded as ``action``, is the planned target plus this bias,
    so ``action`` and ``observation.state`` differ the way they do in teleoperated data.
    """

    SAG_GAIN = 0.2  # fraction of the current arm tracking error added to the bias each frame
    SAG_LIMIT_DEG = 4.0  # per joint; bounds wind-up when the arm is blocked (box, table)

    def __init__(self, env: ManagerBasedRLEnv, scene: WeightSortScene, dataset: LeRobotDataset | None):
        self.env = env
        self.scene = scene
        self.dataset = dataset
        self.steps_per_frame = steps_per_frame(env.cfg)
        self.timing = {"step_s": 0.0, "frame_s": 0.0, "frames": 0, "steps": 0}
        self.bias = np.zeros(6)

    def command(self, target_real: np.ndarray) -> np.ndarray:
        """Command for a planned target: the target plus the current sag bias (arm joints only)."""
        return np.asarray(target_real, dtype=float) + self.bias

    def _update_bias(self, target_real: np.ndarray) -> None:
        error = np.asarray(target_real, dtype=float) - sim_to_real(self.scene.joints_sim())
        self.bias[:5] = np.clip(
            self.bias[:5] + self.SAG_GAIN * error[:5], -self.SAG_LIMIT_DEG, self.SAG_LIMIT_DEG
        )

    def _step(self, target_real: np.ndarray) -> None:
        t0 = time.perf_counter()
        sim_target = self.scene.jaw_stop(target_real)  # the recorded action stays target_real
        action = torch.tensor(real_to_sim(sim_target), dtype=torch.float32, device=self.env.device)[None]
        for _ in range(self.steps_per_frame):
            self.env.step(action)
            self.scene.follow_attached()
        self.timing["step_s"] += time.perf_counter() - t0
        self.timing["steps"] += 1

    def log_timing(self, what: str) -> None:
        t = self.timing
        logger.info(
            "%s: %d control frames, %.3f s/frame stepping, %d recorded frames, %.3f s/frame capture+write",
            what, t["steps"], t["step_s"] / max(t["steps"], 1), t["frames"], t["frame_s"] / max(t["frames"], 1),
        )  # fmt: skip
        self.timing = {"step_s": 0.0, "frame_s": 0.0, "frames": 0, "steps": 0}

    def _frame(self, target_real: np.ndarray, task: str) -> dict:
        frame = {
            "observation.state": sim_to_real(self.scene.joints_sim()).astype(np.float32),
            "action": self.command(target_real).astype(np.float32),
            "task": task,
        }
        for key, sensor in CAMERAS.items():
            frame[f"observation.images.{key}"] = self.scene.camera_rgb(sensor)
        return frame

    def run(self, targets: np.ndarray, task: str | None) -> None:
        """One target per frame; with ``task`` the frames are added to the episode buffer."""
        for target in targets:
            if task is not None:
                t0 = time.perf_counter()
                self.dataset.add_frame(self._frame(target, task))
                self.timing["frame_s"] += time.perf_counter() - t0
                self.timing["frames"] += 1
            self._step(self.command(target))
            self._update_bias(target)

    def hold(self, target: np.ndarray, seconds: float) -> None:
        self.run(np.repeat(np.asarray(target)[None], int(seconds * FPS), axis=0), None)


def discard_episode(rec: Recorder) -> None:
    """Drop the failed episode, or with --keep_failed save it for inspection (marked in generation.json)."""
    if args.keep_failed:
        rec.dataset.save_episode()
    else:
        rec.dataset.clear_episode_buffer()


def log_box(scene: WeightSortScene, box: int, where: str) -> None:
    """Debug line: held box body centre vs TCP, both in the URDF base frame."""
    centre, z_axis = body_centre(scene, box)
    tcp = scene.tcp_urdf()[:3, 3]
    jaw = sim_to_real(scene.joints_sim())[5]
    logger.debug(
        "  box %d %-18s centre %s  tcp %s  dist %.1f mm  tilt %.0f deg  jaw %.1f",
        box, where, centre.round(3), tcp.round(3), 1000 * np.linalg.norm(centre - tcp),
        np.degrees(np.arccos(np.clip(z_axis[2], -1, 1))), jaw,
    )  # fmt: skip


def run_logged(rec: Recorder, scene: WeightSortScene, box: int, motion: Motion, task: str) -> dict | None:
    """Run a motion segment by segment, logging the box after each one, and how far the other boxes
    (stack and zones; they should not move) have moved since the motion started.

    Returns the attach check made right after the pick's "lift" (see ``attach_if_held``), else None.
    """
    others = [i for i in range(len(scene.layout.masses_kg)) if i != box]
    start = {i: scene.box_pose_urdf(i)[0] for i in others}
    attach = None
    for seg in motion.segments:
        if seg.name == "lift":
            scene.unpin([box])  # lifted by the jaws' contact alone
        if seg.name == "loosen" and scene.attached is not None:  # the place's release
            scene.detach()
        rec.run(seg.targets, task)
        log_box(scene, box, seg.name)
        if seg.name == "lift":
            # Attached only once the jaws have lifted it, so a box that was not gripped by both
            # jaws stays behind and the pick fails (user, 2026-12-07).
            attach = attach_if_held(scene, box)
        moved = []
        for i in others:
            origin, z_axis = scene.box_pose_urdf(i)
            shift = 1000 * (origin - start[i])
            if np.linalg.norm(shift) > 1.0:
                tilt = np.degrees(np.arccos(np.clip(z_axis[2], -1, 1)))
                moved.append(f"box {i} {shift.round(1)} mm tilt {tilt:.0f} deg")
        logger.debug("    other boxes moved: %s", "; ".join(moved) or "none over 1 mm")
        actual = sim_to_real(scene.joints_sim())
        logger.debug(
            "    joints actual - planned: %s  (sag bias %s)",
            (actual - seg.targets[-1]).round(1),
            rec.bias[:5].round(1),
        )
    return attach


def attach_if_held(scene: WeightSortScene, box: int) -> dict:
    """Attach ``box`` to the gripper if both jaws press on it (ATTACH_MIN_FORCE_N each) and it sits
    between them (ATTACH_MAX_GAP_M, ATTACH_MIN_JAW). Returns the check (forces in N, gap in m)."""
    centre, _ = body_centre(scene, box)
    gap = np.linalg.norm(centre - scene.tcp_urdf()[:3, 3])
    jaw = scene.jaw_real()
    forces = scene.jaw_box_forces()
    fixed, moving = forces[:, box]
    if gap < ATTACH_MAX_GAP_M and jaw > ATTACH_MIN_JAW and min(fixed, moving) > ATTACH_MIN_FORCE_N:
        scene.attach(box)
    logger.debug(
        "    attached %s (gap %.1f mm, jaw %.1f, force on box %d: fixed jaw %.2f N, moving jaw %.2f N; all %s)",
        scene.attached is not None, 1000 * gap, jaw, box, fixed, moving, forces.round(2).tolist(),
    )  # fmt: skip
    return {
        "attached": scene.attached is not None,
        "gap_m": float(gap),
        "jaw_real": float(jaw),
        "force_fixed_jaw_n": float(fixed),
        "force_moving_jaw_n": float(moving),
    }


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
    scene.set_joints_real(REST_POSE_SIM, real_to_sim)
    stack_offset = rng.uniform(-args.stack_jitter_m, args.stack_jitter_m, size=2)
    scene.set_stack(order, np.tile(stack_offset, (len(order), 1)))
    rec.hold(REST_POSE_SIM, 1.0)  # let the stack settle
    q = REST_POSE_SIM.copy()
    placed: list[tuple[int, np.ndarray]] = []
    done = []  # trials whose box is already in a zone
    schedule = session_schedule(lay, masses)
    for t in schedule[: args.first_trial]:  # debug: already sorted
        scene.put_in_zone(order[t.index], t.side, t.n_already_in_zone)
        placed.append((order[t.index], lay.zone_place_point(t.side, t.n_already_in_zone)))
        done.append(t)
    if args.first_trial:
        rec.hold(REST_POSE_SIM, 1.0)  # let them settle
    last = None if args.max_trials is None else args.first_trial + args.max_trials
    trials = schedule[args.first_trial : last]
    for k, trial in enumerate(trials):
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
        # The stack stays put while the top box is gripped, and the boxes under it while it is lifted
        # (WeightSortScene.pin; run_logged releases the top box at the lift and attaches it after).
        scene.pin(order[trial.index :])
        attach = run_logged(rec, scene, box, pick, FULL_TASK)
        scene.unpin()
        lifted, _ = body_centre(scene, box)
        attached = attach is not None and attach["attached"]
        ok_pick = attached and lifted[2] - z0 > LIFT_MIN_M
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
            "attach_after_lift": attach,
        }
        if not ok_pick:
            discard_episode(rec)
            entry["place_ok"] = None
            log.append(entry)
            logger.warning(
                "session %d trial %d: pick failed (lift %.3f m)", session, trial.index, entry["lift_m"]
            )
            return False
        # The program part of the real robot, recorded: to the weighing pose, then the weighing strokes
        # (the force is not simulated; the motion is). Both run at fixed speed, no time jitter.
        tcp = scene.tcp_urdf()
        offset_tcp = tcp[:3, :3].T @ (lifted - tcp[:3, 3])
        to_weigh = planner.program_move(pick.targets[-1], WEIGH_POSE_REAL, WEIGH.approach_speed_deg_s)
        rec.run(to_weigh.targets, FULL_TASK)
        log_box(scene, box, "at weighing pose")
        weigh = planner.weigh(WEIGH_POSE_REAL, WEIGH)
        rec.run(weigh.targets, FULL_TASK)
        log_box(scene, box, "weighed")
        n_pick, n_to_weigh, n_weigh = len(pick.targets), len(to_weigh.targets), len(weigh.targets)
        # Place.
        target = lay.zone_place_point(trial.side, trial.n_already_in_zone)
        # On top of a box already in the zone: aim at where that box actually is, as the operator does.
        # Aiming at the zone centre put the body on the groove rim of a box that had landed 1 cm off,
        # and it slid off (2026-12-07).
        below = [b for (b, _), t in zip(placed, done, strict=True) if t.side == trial.side]
        if below:
            target[:2] = body_centre(scene, below[-1])[0][:2]
        try:
            # Lift over the remaining stack and both zones before crossing to the target zone.
            in_zone = {side: sum(1 for t in done if t.side == side) for side in ("left", "right")}
            # Another box to pick: end at its ready pose instead of the rest pose (user, 2026-12-07).
            end = REST_POSE_SIM
            if k + 1 < len(trials):
                end = planner.ready_pose(body_centre(scene, order[trials[k + 1].index])[0])
            place: Motion = planner.place(
                target,
                start=WEIGH_POSE_REAL,
                rest=end,
                task=f"Place the object in the {trial.side} bin",
                clear_z=lay.clear_tcp_z(trial.n_left_in_stack - 1, in_zone),
                offset_tcp=offset_tcp,
                min_tilt_deg=planner.cfg.stack_place_tilt_deg if below else None,
                tilt_raise_radius_m=lay.box.body_radius if below else 0.0,
            )
        except ValueError as err:
            logger.warning("session %d trial %d: no place plan (%s)", session, trial.index, err)
            discard_episode(rec)
            entry["place_ok"] = None
            log.append(entry)
            return False
        run_logged(rec, scene, box, place, FULL_TASK)
        rec.hold(place.targets[-1], 0.5)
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
                # Frame ranges [start, end) of the episode's parts, for split_full_episodes.py.
                "segments": {
                    "pick": [0, n_pick],
                    "to_weigh": [n_pick, n_pick + n_to_weigh],
                    "weigh": [n_pick + n_to_weigh, n_pick + n_to_weigh + n_weigh],
                    "place": [
                        n_pick + n_to_weigh + n_weigh,
                        n_pick + n_to_weigh + n_weigh + len(place.targets),
                    ],
                },
                "split_tasks": {"pick": pick.task, "place": place.task},
            }
        )
        log.append(entry)
        if not ok_place:
            discard_episode(rec)
            logger.warning("session %d trial %d: place failed %s", session, trial.index, errors)
            return False
        rec.log_timing("episode")
        rec.dataset.save_episode()
        q = place.targets[-1].copy()
        logger.info(
            "session %d trial %d: %s g -> %s ok",
            session,
            trial.index,
            round(trial.mass_kg * 1000),
            trial.side,
        )
    return True


def check_scene(env: ManagerBasedRLEnv, scene: WeightSortScene, run_dir: Path) -> None:
    """Stack the boxes at rest, then report where everything settled and save one frame per camera."""
    from PIL import Image

    lay = scene.layout
    rec = Recorder(env, scene, None)
    scene.set_joints_real(REST_POSE_SIM, real_to_sim)
    order = list(range(len(lay.masses_kg)))  # box 0 on top
    scene.set_stack(order)
    rec.hold(REST_POSE_SIM, 2.0)
    rec.log_timing("settle")
    for level, box in enumerate(reversed(order)):
        origin, z_axis = scene.box_pose_urdf(box)
        want = np.r_[lay.stack_xy, lay.box_bottom_z(level, on_riser=True)]
        logger.info(
            "box %d level %d: at %s, intended %s, error %.1f mm, z-axis z %.3f",
            box, level, origin.round(4), want.round(4), 1000 * np.linalg.norm(origin - want), z_axis[2],
        )  # fmt: skip
    q = sim_to_real(scene.joints_sim())
    logger.info("joints (real units) %s vs commanded %s", q.round(1), REST_POSE_SIM)
    logger.info("TCP (URDF frame) %s", scene.tcp_urdf()[:3, 3].round(4))
    for key, sensor in CAMERAS.items():
        path = run_dir / f"check_{key}.png"
        Image.fromarray(scene.camera_rgb(sensor)).save(path)
        logger.info("saved %s", path)


def main() -> None:
    # Isaac Lab configures the root logger before this runs, so give this script its own handler.
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if args.log_segments else logging.INFO)
    logger.propagate = False
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    run_dir = args.out_dir / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    layout = TaskLayout()
    workshop_assets = args.workshop_dir / "source/sim_to_real_so101/assets"
    effort = {} if args.gripper_effort_nm is None else {"gripper_effort_nm": args.gripper_effort_nm}
    env_cfg = make_env_cfg(layout, workshop_assets, run_dir / "assets", **effort)
    env_cfg.seed = args.seed
    # Render once per recorded frame (the cameras are read once per frame); the default renders
    # every env step, i.e. twice per frame at 60 Hz control.
    env_cfg.sim.render_interval = env_cfg.decimation * steps_per_frame(env_cfg)
    env = ManagerBasedRLEnv(cfg=env_cfg)
    env.reset()
    kin = Kinematics("usd")
    scene = WeightSortScene(env, layout, kin)
    scene.set_robot_color(ROBOT_ORANGE)
    scene.set_jaw_pad_friction(BOX_STATIC_FRICTION, BOX_DYNAMIC_FRICTION)
    surface = scene.surface_z_urdf()
    logger.info(
        "Table (mat top) in URDF base frame: z = %.4f m (layout default %.4f)", surface, layout.table_z
    )
    scene.layout = dataclasses.replace(layout, table_z=surface)
    logger.info("world <- URDF base:\n%s", scene.world_from_urdf.round(4))
    if args.check_scene:
        check_scene(env, scene, run_dir)
        env.close()
        return
    planner = Planner(kin, MotionConfig(fps=FPS, wrist_roll_deg=args.wrist_roll_deg))

    dataset = LeRobotDataset.create(
        args.repo_id,
        FPS,
        features(),
        root=run_dir / "dataset",
        robot_type="so_follower",
        use_videos=True,
        image_writer_threads=4,
    )
    rec = Recorder(env, scene, dataset)
    meta = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "seed": args.seed,
        "git_commit": git_commit(),
        "layout": dataclasses.asdict(scene.layout),
        "motion": dataclasses.asdict(planner.cfg),
        "world_from_urdf": scene.world_from_urdf.tolist(),
        "held_box_attached": "after the lift, if both jaws press on it, to the release; else pick failed",  # see WeightSortScene.attach
        "stack_pinned_during_pick": "x100 mass: gripped box until the lift, boxes below until lifted",
        "attach_max_gap_m": ATTACH_MAX_GAP_M,
        "attach_min_jaw": ATTACH_MIN_JAW,
        "attach_min_force_n": ATTACH_MIN_FORCE_N,
        "episode_format": "full",  # one episode per box: pick, to_weigh, weigh, place (see "segments")
        "full_task": FULL_TASK,
        "weigh": dataclasses.asdict(WEIGH),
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
