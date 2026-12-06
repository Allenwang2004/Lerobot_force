"""Scripted pick and place motions for the stacked-box task, as joint targets at a fixed rate.

Motions mimic the E033 teleoperated demonstrations: the gripper comes in from the robot's side,
tilted down about 17 deg (the tilt of the weighing pose), wrist roll about 90 deg, and grips the
body of the box below its lid. Each motion is a list of segments; a segment is an (N, 6) array of
joint targets in real robot units (deg x5, gripper 0-100), one row per frame.

- Pick (instruction "Pick up the object"): rest -> behind the top box -> forward onto the body ->
  close -> lift. Ends lifted, as the recorded pick episodes do; the program then moves the arm to
  the weighing pose.
- Place (instruction "Place the object in the left/right bin"): weighing pose -> above the zone ->
  down -> open -> back off -> rest, as the recorded place episodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import REST_POSE_REAL, Kinematics, approach_direction

GRIPPER_OPEN = 55.0  # real units; E033 place demos opened to 52-63
GRIPPER_CLOSED = 0.0  # commanded; the box stops the jaw (E033 holding about 28-32)


@dataclass
class MotionConfig:
    """Timing (s) and geometry (m, deg) of the scripted motions."""

    fps: float = 30.0
    tilt_deg: float = 17.0  # preferred; raised per motion (up to max_tilt_deg) where the arm needs it
    max_tilt_deg: float = 45.0
    wrist_roll_deg: float = 90.0
    standoff_m: float = 0.06  # pre-grasp / retreat distance along the approach
    lift_m: float = 0.08  # pick ends this far above the grasp point
    place_clearance_m: float = 0.004  # release this far above the resting height
    place_hover_m: float = 0.04  # come in this far above the release point
    hold_s: float = 0.5
    transit_s: float = 2.5
    approach_s: float = 1.2
    grip_s: float = 0.8
    lift_s: float = 1.2
    release_s: float = 0.6
    retreat_s: float = 1.0
    time_scale: float = 1.0  # > 1 slows every segment down
    max_ik_error_m: float = 0.003


@dataclass
class Segment:
    name: str
    targets: np.ndarray  # (N, 6) real units


@dataclass
class Motion:
    task: str
    segments: list[Segment] = field(default_factory=list)

    @property
    def targets(self) -> np.ndarray:
        return np.concatenate([s.targets for s in self.segments])

    def segment_bounds(self) -> list[tuple[str, int, int]]:
        bounds, start = [], 0
        for s in self.segments:
            bounds.append((s.name, start, start + len(s.targets)))
            start += len(s.targets)
        return bounds


def min_jerk(n: int) -> np.ndarray:
    """(n,) progress from just above 0 to 1 with zero velocity and acceleration at both ends."""
    s = np.arange(1, n + 1) / n
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Planner:
    """Builds pick / place motions with ``Kinematics`` (model ``"usd"`` for Isaac Sim)."""

    def __init__(self, kinematics: Kinematics, cfg: MotionConfig | None = None):
        self.kin = kinematics
        self.cfg = cfg or MotionConfig()

    def _frames(self, seconds: float) -> int:
        return max(2, int(round(seconds * self.cfg.time_scale * self.cfg.fps)))

    def _ik(
        self, position: np.ndarray, seed_real: np.ndarray, target_xy: np.ndarray, tilt_deg: float
    ) -> np.ndarray:
        cfg = self.cfg
        q, pos_err, _ = self.kin.ik(
            position,
            approach_direction(target_xy, np.deg2rad(tilt_deg)),
            np.deg2rad(cfg.wrist_roll_deg),
            np.deg2rad(seed_real[:5]),
        )
        if pos_err > cfg.max_ik_error_m:
            raise ValueError(
                f"IK misses {position.round(3)} by {pos_err * 1000:.1f} mm (tilt {tilt_deg:.0f} deg)"
            )
        return np.rad2deg(q)

    def choose_tilt(self, points_for_tilt, seed_real: np.ndarray, target_xy: np.ndarray) -> float:
        """Smallest tilt from ``tilt_deg`` up (2 deg steps) at which every key point is reachable.

        ``points_for_tilt(tilt)`` returns the key points of a motion (they can depend on the
        tilt, e.g. the stand-off point). Close to the base and high up (behind the top box) the
        preferred tilt runs into the joint limits. One tilt is used for a whole motion so the
        gripper does not turn mid-line.
        """
        cfg = self.cfg
        for tilt in np.arange(cfg.tilt_deg, cfg.max_tilt_deg + 1e-9, 2.0):
            try:
                seed = seed_real
                for p in points_for_tilt(tilt):
                    seed = np.r_[self._ik(p, seed, target_xy, tilt), seed_real[5]]
                return float(tilt)
            except ValueError:
                continue
        raise ValueError(
            f"No tilt up to {cfg.max_tilt_deg} deg reaches {[p.round(3) for p in points_for_tilt(cfg.tilt_deg)]}"
        )

    def joint_move(self, name: str, start: np.ndarray, goal: np.ndarray, seconds: float) -> Segment:
        s = min_jerk(self._frames(seconds))[:, None]
        return Segment(name, start + s * (goal - start))

    def line(
        self,
        name: str,
        start: np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
        gripper: float,
        seconds: float,
        target_xy: np.ndarray,
        tilt_deg: float,
    ) -> Segment:
        """Straight TCP line p0 -> p1 (min-jerk timing), IK warm-started frame by frame."""
        rows, seed = [], start
        for s in min_jerk(self._frames(seconds)):
            arm = self._ik(p0 + s * (p1 - p0), seed, target_xy, tilt_deg)
            seed = np.r_[arm, gripper]
            rows.append(seed)
        return Segment(name, np.array(rows))

    def hold(self, name: str, q: np.ndarray, seconds: float) -> Segment:
        return Segment(name, np.repeat(q[None], self._frames(seconds), axis=0))

    def gripper_move(self, name: str, q: np.ndarray, goal: float, seconds: float) -> Segment:
        g = q.copy()
        g[5] = goal
        return self.joint_move(name, q, g, seconds)

    # ------------------------------------------------------------------ motions

    def pick(
        self, grasp_point: np.ndarray, start: np.ndarray = REST_POSE_REAL, task: str = "Pick up the object"
    ) -> Motion:
        """Pick the box whose body centre is at ``grasp_point`` (URDF base frame, m)."""
        cfg = self.cfg
        xy = grasp_point[:2]
        start = np.asarray(start, dtype=float)
        lifted = grasp_point + np.array([0.0, 0.0, cfg.lift_m])

        def pre_for(tilt: float) -> np.ndarray:
            return grasp_point - cfg.standoff_m * approach_direction(xy, np.deg2rad(tilt))

        # The lift is checked along with the grasp: seeded from the grasp it stays on the same branch.
        tilt = self.choose_tilt(lambda t: [grasp_point, pre_for(t), lifted], start, xy)
        pre = pre_for(tilt)
        q_grasp = self._ik(grasp_point, start, xy, tilt)
        q_pre = np.r_[self._ik(pre, np.r_[q_grasp, GRIPPER_OPEN], xy, tilt), GRIPPER_OPEN]
        m = Motion(task)
        m.segments.append(self.hold("start", start, cfg.hold_s))
        m.segments.append(self.joint_move("to_pregrasp", start, q_pre, cfg.transit_s))
        m.segments.append(
            self.line("approach", q_pre, pre, grasp_point, GRIPPER_OPEN, cfg.approach_s, xy, tilt)
        )
        q = m.segments[-1].targets[-1]
        m.segments.append(self.gripper_move("close", q, GRIPPER_CLOSED, cfg.grip_s))
        q = m.segments[-1].targets[-1]
        m.segments.append(self.line("lift", q, grasp_point, lifted, GRIPPER_CLOSED, cfg.lift_s, xy, tilt))
        m.segments.append(self.hold("lifted", m.segments[-1].targets[-1], cfg.hold_s))
        return m

    def place(
        self,
        release_point: np.ndarray,
        start: np.ndarray,
        task: str,
        rest: np.ndarray = REST_POSE_REAL,
        clear_z: float | None = None,
    ) -> Motion:
        """Place the held box so its body centre ends at ``release_point`` (URDF base frame, m).

        ``release_point`` is where the TCP must be when the jaw opens; in simulation pass the box
        target corrected by the measured box-to-TCP offset.

        ``clear_z`` (m): lowest TCP height at which the held box passes over everything on the
        table (see ``TaskLayout.clear_tcp_z``). If the start is below it, the box is first lifted
        straight up to it, carried across at that height and lowered straight onto the zone.
        Without it the transit is a plain joint move, which can sweep through the stack.
        """
        cfg = self.cfg
        xy = release_point[:2]
        release = release_point + np.array([0.0, 0.0, cfg.place_clearance_m])
        hover = release + np.array([0.0, 0.0, cfg.place_hover_m])
        if clear_z is not None:
            hover[2] = max(hover[2], clear_z)
        start = np.asarray(start, dtype=float)
        rise = None
        if clear_z is not None:
            p0 = self.kin.fk(np.deg2rad(start[:5]))[:3, 3]
            if p0[2] < clear_z:
                rise = (p0, np.array([p0[0], p0[1], clear_z]))

        def back_for(tilt: float) -> np.ndarray:
            return (
                release
                - cfg.standoff_m * approach_direction(xy, np.deg2rad(tilt))
                + np.array([0.0, 0.0, 0.02])
            )

        tilt = self.choose_tilt(lambda t: [release, hover, back_for(t)], start, xy)
        back = back_for(tilt)
        q_release = self._ik(release, start, xy, tilt)
        q_hover = np.r_[self._ik(hover, np.r_[q_release, start[5]], xy, tilt), start[5]]
        m = Motion(task)
        m.segments.append(self.hold("start", start, cfg.hold_s))
        q = start
        if rise is not None:
            p0, p1 = rise
            rise_tilt = self.choose_tilt(lambda t: [p0, p1], start, p0[:2])
            m.segments.append(self.line("rise", start, p0, p1, start[5], cfg.lift_s, p0[:2], rise_tilt))
            q = m.segments[-1].targets[-1]
        m.segments.append(self.joint_move("to_hover", q, q_hover, cfg.transit_s))
        lower_s = cfg.approach_s * max(1.0, (hover[2] - release[2]) / cfg.place_hover_m) ** 0.5
        m.segments.append(self.line("lower", q_hover, hover, release, start[5], lower_s, xy, tilt))
        q = m.segments[-1].targets[-1]
        m.segments.append(self.gripper_move("open", q, GRIPPER_OPEN, cfg.release_s))
        q = m.segments[-1].targets[-1]
        m.segments.append(self.line("retreat", q, release, back, GRIPPER_OPEN, cfg.retreat_s, xy, tilt))
        q = m.segments[-1].targets[-1]
        m.segments.append(self.joint_move("to_rest", q, np.asarray(rest, dtype=float), cfg.transit_s))
        m.segments.append(self.hold("rest", np.asarray(rest, dtype=float), cfg.hold_s))
        return m

    def program_move(self, start: np.ndarray, goal: np.ndarray, speed_deg_s: float = 20.0) -> Segment:
        """Linear joint move at a bounded speed, as ``move_joints_linear`` on the real robot.

        Not recorded: on the robot this is the program's move to the weighing pose.
        """
        n = max(2, int(np.ceil(np.max(np.abs(goal - start)) / speed_deg_s * self.cfg.fps)))
        s = (np.arange(1, n + 1) / n)[:, None]
        return Segment("program_to_weigh", start + s * (goal - start))
