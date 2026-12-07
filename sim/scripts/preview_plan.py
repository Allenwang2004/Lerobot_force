#!/usr/bin/env python
"""Kinematic preview of one scripted session (4 boxes), rendered to MP4 without Isaac Sim.

Draws the SO-101 as a stick figure from the same planner and kinematics the Isaac Sim generator
uses, with the boxes, the riser and the two zones. No physics: a box follows the gripper between
"close" and "open" and drops straight onto its stack. Use it to check the motions, the order of
phases and the layout, not the grasp itself.

    python sim/scripts/preview_plan.py --out outputs/sim_preview/session.mp4 --seed 0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weight_sort_sim.kinematics import REST_POSE_SIM, Kinematics  # noqa: E402
from weight_sort_sim.layout import SIDES, TaskLayout, random_stack, session_schedule  # noqa: E402
from weight_sort_sim.planner import GRIPPER_CLOSED, MotionConfig, Planner, Segment  # noqa: E402

logger = logging.getLogger(__name__)

# Weighing pose of orange_robot (experiments/e033/weigh_pose_orange_robot.json), gripper commanded closed.
WEIGH_POSE_REAL = np.array(
    [-38.37, -1.80, 63.25, -44.35, -90.0, GRIPPER_CLOSED]
)  # E033 pose, roll turned camera-up


def build_timeline(layout: TaskLayout, planner: Planner, stack_masses: list[float]) -> list[dict]:
    """Per-frame records: joint targets, phase label, and which box is held / released."""
    frames: list[dict] = []
    q = REST_POSE_SIM.copy()

    def add(segment: Segment, phase: str, trial: int, held: int | None, event: dict | None = None) -> None:
        for i, row in enumerate(segment.targets):
            frames.append(
                {
                    "q": row,
                    "phase": phase,
                    "trial": trial,
                    "held": held,
                    "event": event if i == len(segment.targets) - 1 else None,
                }
            )

    done = []
    for t in session_schedule(layout, stack_masses):
        pick = planner.pick(layout.stack_grasp_point(t.n_left_in_stack), start=q)
        for seg in pick.segments:
            held = t.box if seg.name in ("lift", "lifted") else None
            event = {"grab": t.box} if seg.name == "close" else None
            add(seg, "1 pick (policy): " + pick.task, t.index, held, event)
        q = pick.targets[-1]
        to_weigh = planner.program_move(q, WEIGH_POSE_REAL)
        add(to_weigh, "2 program: move to weighing pose", t.index, t.box)
        q = to_weigh.targets[-1]
        stroke_up = q + np.array([0, -12.0, 4.0, 0, 0, 0])
        for k in range(3):  # shortened stand-in for the weighing strokes (about 14.5 s on the robot)
            add(
                planner.joint_move("up", q, stroke_up, 0.5),
                f"2 program: weighing stroke {k + 1}/3",
                t.index,
                t.box,
            )
            add(
                planner.joint_move("down", stroke_up, q, 0.5),
                f"2 program: weighing stroke {k + 1}/3",
                t.index,
                t.box,
            )
        task = f"Place the object in the {t.side} bin"
        in_zone = {side: sum(1 for d in done if d.side == side) for side in SIDES}
        place = planner.place(
            layout.zone_place_point(t.side, t.n_already_in_zone),
            start=q,
            task=task,
            clear_z=layout.clear_tcp_z(t.n_left_in_stack - 1, in_zone),
        )
        done.append(t)
        for seg in place.segments:
            held = t.box if seg.name in ("start", "rise", "to_hover", "lower") else None
            event = (
                {"release": t.box, "side": t.side, "level": t.n_already_in_zone}
                if seg.name == "open"
                else None
            )
            add(seg, f"3 place (policy): {task}  [{t.mass_kg * 1000:.0f} g]", t.index, held, event)
        q = place.targets[-1]
    return frames


def cylinder_lines(centre_bottom: np.ndarray, radius: float, height: float, n: int = 24) -> list[np.ndarray]:
    a = np.linspace(0, 2 * np.pi, n)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a), np.zeros_like(a)], axis=1)
    bottom, top = centre_bottom + ring, centre_bottom + ring + np.array([0, 0, height])
    lines = [bottom, top]
    for i in range(0, n, 6):
        lines.append(np.stack([bottom[i], top[i]]))
    return lines


def render(
    frames: list[dict],
    layout: TaskLayout,
    kin: Kinematics,
    stack_masses: list[float],
    out: Path,
    fps: int,
    speed: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    box = layout.box
    # Box bottoms (top of the stack first).
    n = layout.n_boxes
    boxes = {i: layout.stack_xy.tolist() + [layout.box_bottom_z(n - 1 - i, on_riser=True)] for i in range(n)}
    boxes = {i: np.array(p) for i, p in boxes.items()}
    colors = {i: ("tab:red" if m > 0.04 else "tab:blue") for i, m in enumerate(stack_masses)}
    grab_offset: dict[int, np.ndarray] = {}

    fig = plt.figure(figsize=(12, 6.2))
    views = [("approx. external camera view (top-left)", 55, 96), ("from behind the robot", 22, 180)]
    axes = [fig.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]
    writer = FFMpegWriter(fps=fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, int(round(speed * 30 / fps)))
    with writer.saving(fig, str(out), dpi=90):
        for f in frames[::step] + [frames[-1]]:
            q_rad = np.deg2rad(f["q"][:5])
            poses = kin.frames(q_rad)
            tcp = poses[-1]
            if f["held"] is not None:
                b = f["held"]
                if b not in grab_offset:
                    grab_offset[b] = boxes[b] - tcp[:3, 3]
                boxes[b] = tcp[:3, 3] + grab_offset[b]
            pts = np.array([[0, 0, layout.table_z]] + [p[:3, 3] for p in poses])
            jaw = np.deg2rad(-10 + f["q"][5] * 1.1)
            tip_a = tcp[:3, 3] + 0.02 * tcp[:3, 1] * (0.3 + np.sin(max(jaw, 0)))
            tip_b = tcp[:3, 3] - 0.02 * tcp[:3, 1] * (0.3 + np.sin(max(jaw, 0)))
            for ax, (title, elev, azim) in zip(axes, views, strict=True):
                ax.cla()
                ax.set_title(title, fontsize=9)
                ax.view_init(elev=elev, azim=azim)
                ax.set_xlim(-0.05, 0.40)
                ax.set_ylim(-0.22, 0.22)
                ax.set_zlim(layout.table_z, layout.table_z + 0.30)
                ax.set_box_aspect((0.45, 0.44, 0.30))
                ax.set_xlabel("x fwd (m)", fontsize=7)
                ax.set_ylabel("y left (m)", fontsize=7)
                ax.tick_params(labelsize=6)
                # Riser and zones.
                rx, ry = layout.riser_size_xy
                sx, sy = layout.stack_xy
                corners = np.array(
                    [
                        [sx - rx / 2, sy - ry / 2],
                        [sx + rx / 2, sy - ry / 2],
                        [sx + rx / 2, sy + ry / 2],
                        [sx - rx / 2, sy + ry / 2],
                        [sx - rx / 2, sy - ry / 2],
                    ]
                )
                for z in (layout.table_z, layout.table_z + layout.riser_height):
                    ax.plot(corners[:, 0], corners[:, 1], z, color="0.5", lw=1)
                for side in SIDES:
                    c = layout.zone_xy(side)
                    a = np.linspace(0, 2 * np.pi, 40)
                    ax.plot(
                        c[0] + 0.045 * np.cos(a),
                        c[1] + 0.045 * np.sin(a),
                        layout.table_z,
                        color="0.6",
                        ls="--",
                        lw=1,
                    )
                    ax.text(c[0] + 0.05, c[1], layout.table_z, side, fontsize=7)
                for i, bottom in boxes.items():
                    for line in cylinder_lines(bottom, box.body_radius, box.body_height):
                        ax.plot(*line.T, color=colors[i], lw=0.8)
                    for line in cylinder_lines(
                        bottom + np.array([0, 0, box.body_height]), box.lid_radius, box.lid_height
                    ):
                        ax.plot(*line.T, color=colors[i], lw=0.8)
                ax.plot(*pts.T, "-o", color="k", lw=2.5, ms=3)
                ax.plot(*np.stack([tip_a, tip_b]).T, color="tab:green", lw=3)
            fig.suptitle(
                f"trial {f['trial'] + 1}/4   {f['phase']}\nred = 50 g (heavy -> right), blue = 30 g (light -> left)",
                fontsize=10,
            )
            writer.grab_frame()
            ev = f["event"]
            if ev and "release" in ev:
                b = ev["release"]
                xy = layout.zone_xy(ev["side"])
                boxes[b] = np.array([xy[0], xy[1], layout.box_bottom_z(ev["level"], on_riser=False)])
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/sim_preview/session.mp4"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--speed", type=float, default=2.0, help="playback speed vs real time")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    layout = TaskLayout()
    kin = Kinematics("usd")
    planner = Planner(kin, MotionConfig())
    stack = random_stack(layout, np.random.default_rng(args.seed))
    logger.info("Stack top->bottom (g): %s", [round(m * 1000) for m in stack])
    frames = build_timeline(layout, planner, stack)
    logger.info(
        "%d frames (%.0f s at 30 fps); rendering at %.1fx speed", len(frames), len(frames) / 30, args.speed
    )
    render(frames, layout, kin, stack, args.out, args.fps, args.speed)
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
