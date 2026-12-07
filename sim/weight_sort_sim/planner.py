"""Scripted pick and place motions for the stacked-box task, as joint targets at a fixed rate.

Motions mimic the E033 teleoperated demonstrations: the gripper comes in from the robot's side,
tilted down about 17 deg (the tilt of the weighing pose), with the jaws opening horizontally, and
grips the body of the box below its lid.

Wrist roll is -90 deg: the wrist camera mount (as in the NVIDIA workshop gripper) is then above the
jaws. At +90 deg it hangs about 6 cm below them and runs into the boxes under the one being picked.
The E033 demonstrations used about +90 deg without a camera mounted; they will be re-recorded at
the camera-up orientation.

The TCP (URDF ``gripper_frame_link``) lies on the inner face of the fixed jaw, at its tip, not
between the jaws. The grasp therefore puts the box body between the jaws, beside the TCP:
``MotionConfig.grasp_offset_tcp`` is the body centre in the TCP frame at the approach and
``MotionConfig.held_offset_tcp`` after the jaw has closed (the moving jaw is on the
TCP's -x side). Each motion is a list of segments; a segment is an (N, 6) array of
joint targets in real robot units (deg x5, gripper 0-100), one row per frame.

- Pick (instruction "Pick up the object"): rest -> behind the top box -> forward onto the body ->
  close -> lift. Ends lifted, as the recorded pick episodes do; the program then moves the arm to
  the weighing pose.
- Weigh: as ``scripts/hpi_weigh_routine.py`` on the real robot (``WeighConfig``): still at the
  weighing pose, then straight up and down strokes of the TCP.
- Place (instruction "Place the object in the left/right bin"): weighing pose -> above the zone ->
  down -> open -> back off -> rest, as the recorded place episodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import REST_POSE_SIM, Kinematics, approach_direction

# Real units, for the release: fully open, as requested (2026-12-07). At 55 (E033 place demos opened
# to 52-63) the anti-slip pads dragged the released box about 2 cm during the retreat in sim.
GRIPPER_OPEN = 100.0
# Real units, for the pick approach: fully open, then closed on the box. Tilted 17 deg, the open
# jaws must clear the lids of the box and the one below: with 3.5 cm lid radius, at 55 the clearance
# was about 1 mm (URDF jaw meshes), fully open 7-9 mm.
GRIPPER_OPEN_PICK = 100.0
GRIPPER_CLOSED = 0.0  # commanded; the box stops the jaw (E033 holding about 28-32)
# Real units: the release first only loosens the grip (the jaws stop on the body at about 57 in sim),
# then the jaws slide off the body, then open fully (user, 2026-12-07).
GRIPPER_LOOSE = 70.0


@dataclass
class WeighConfig:
    """The real weighing routine, as run in E033: the defaults of ``WeighRoutineConfig`` in
    ``src/lerobot/robots/so_follower/dynamics/weigh_routine.py`` (copied: that package imports the
    robot drivers, which the Isaac Lab container does not have)."""

    stroke_height_m: float = 0.10  # vertical TCP travel of one stroke
    stroke_duration_s: float = 1.5  # one up (or down) stroke, constant joint velocity
    n_strokes: int = 3  # up+down pairs
    hold_s: float = 0.5  # still at the bottom and at the top of every stroke, and at the end
    warmup_s: float = 2.0  # still at the weighing pose before the first stroke
    approach_speed_deg_s: float = 20.0  # joint speed of the program move to the weighing pose


@dataclass
class MotionConfig:
    """Timing (s) and geometry (m, deg) of the scripted motions."""

    fps: float = 30.0
    tilt_deg: float = 17.0  # preferred; raised per motion (up to max_tilt_deg) where the arm needs it
    max_tilt_deg: float = 45.0
    wrist_roll_deg: float = -90.0  # camera mount above the jaws (see the module docstring)
    standoff_m: float = 0.06  # retreat distance along the approach after the release
    # Pick, as in the E033 demonstrations: the gripper is set level behind the box, then the wrist
    # is held still and shoulder lift and elbow carry it straight forward (the demos reached about
    # 10 cm). Level because the closing jaw sweeps an arc in the jaw plane, and tilted that plane
    # cuts through the lids above and below the 1.9 cm body; the grasp tilts only as far as the
    # joint limits require. The reach is the longest of pick_standoffs_m that the arm can do with
    # the wrist fixed.
    pick_tilt_deg: float = 0.0
    pick_standoffs_m: tuple[float, ...] = (0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04)
    lift_m: float = 0.08  # pick ends this far above the grasp point
    ready_z_m: float = 0.13  # TCP height the pick rises to from rest before turning the wrist
    place_clearance_m: float = 0.004  # release this far above the resting height
    # Place level, like the pick, on the zone's riser, and pull the jaws out level (2026-12-07).
    place_tilt_deg: float = 0.0
    # Onto another box: tilted (jaw tips down), so the jaws' thick base stays off the lower box's lid,
    # which stopped a level box 8 mm high (user, 2026-12-07).
    stack_place_tilt_deg: float = 10.0
    place_hover_m: float = 0.04  # come in this far above the release point
    hold_s: float = 0.5
    transit_s: float = 2.5
    # Carrying a held box to the zone, twice transit_s: the box crept out of the jaws at 2.5 s (sim, 2026-12-07).
    carry_s: float = 5.0
    turn_clear_m: float = 0.05  # extra TCP height for the wrist turn after a place
    approach_s: float = 1.2
    grip_s: float = 0.8
    # Closing on a box. 1.6 s let even a 50 g box slide out toward the jaw tips (sim, 2026-12-07).
    close_s: float = 0.8
    lift_s: float = 1.2
    release_s: float = 0.6
    retreat_s: float = 1.0
    time_scale: float = 1.0  # > 1 slows every segment down
    max_ik_error_m: float = 0.003
    # Arm segments are slowed down until no joint target moves more than this per frame; near the
    # folded end of the workspace a short TCP line can need a large shoulder swing. The E033
    # teleoperated episodes peak at 1.7-5.0 deg/frame.
    max_joint_step_deg: float = 3.0
    # Body centre in the TCP frame (m): toward the moving jaw (-x), below the TCP (-y; y is up at the
    # level, camera-up grasp) and back from the jaw tip (-z).
    # Height: the fixed jaw (URDF mesh) is 15.4-16.7 mm thick 1-3 cm back from its tip and 19.3 mm at
    # 3-4.5 cm; the body shows 17 mm between the lid above and the 2 mm groove of the box below. So the
    # jaws grip 2.5 cm back (16.7 mm of jaw in 17 mm of body) and 1 mm above the body centre, the middle
    # of the visible body. At 3 cm and 3 mm the fixed jaw pressed the lid up and tipped the stack; at
    # 2 cm the jaws squeezed a 30 g box out toward their tips (sim, 2026-12-07).
    # Now 2 cm back, nearer the jaw tips, as the real robot holds it (photo, user, 2026-12-07); with
    # the current jaw mapping the jaws then stop on the body at about 52 instead of 58 (URDF mesh).
    # 1.5 cm: the box pitched up to 28 deg in the jaws at the lift and one fell at the place.
    grasp_offset_tcp: tuple[float, float, float] = (-0.040, -0.001, -0.020)
    # Held: the fixed jaw 1 mm from the body (2.9 cm radius + 1 mm); the pick moves there before closing.
    held_offset_tcp: tuple[float, float, float] = (-0.030, -0.001, -0.020)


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

    def tcp_for_centre(
        self,
        centre: np.ndarray,
        offset_tcp: np.ndarray,
        seed_real: np.ndarray,
        target_xy: np.ndarray,
        tilt: float,
    ) -> np.ndarray:
        """TCP position that puts a body held at ``offset_tcp`` (TCP frame) at ``centre`` (URDF frame).

        Fixed-point iteration: the TCP orientation, and so the offset in the base frame, depends on
        where the TCP is.
        """
        cfg = self.cfg
        p = np.asarray(centre, dtype=float).copy()
        for _ in range(3):
            q, _, _ = self.kin.ik(
                p, approach_direction(target_xy, np.deg2rad(tilt)), np.deg2rad(cfg.wrist_roll_deg),
                np.deg2rad(seed_real[:5]),
            )  # fmt: skip
            p = centre - self.kin.fk(q)[:3, :3] @ offset_tcp
        return p

    def choose_tilt(
        self, points_for_tilt, seed_real: np.ndarray, target_xy: np.ndarray, min_tilt: float | None = None
    ) -> float:
        """Smallest tilt from ``min_tilt`` (default ``tilt_deg``) up, in 2 deg steps, at which every
        key point is reachable.

        ``points_for_tilt(tilt)`` returns the key points of a motion (they can depend on the
        tilt, e.g. the stand-off point). Close to the base and high up (behind the top box) the
        preferred tilt runs into the joint limits. One tilt is used for a whole motion so the
        gripper does not turn mid-line.
        """
        cfg = self.cfg
        start_tilt = cfg.tilt_deg if min_tilt is None else min_tilt
        for tilt in np.arange(start_tilt, cfg.max_tilt_deg + 1e-9, 2.0):
            try:
                seed = seed_real
                for p in points_for_tilt(tilt):
                    seed = np.r_[self._ik(p, seed, target_xy, tilt), seed_real[5]]
                return float(tilt)
            except ValueError:
                continue
        raise ValueError(
            f"No tilt up to {cfg.max_tilt_deg} deg reaches {[p.round(3) for p in points_for_tilt(start_tilt)]}"
        )

    def _slowdown(self, targets: np.ndarray, start: np.ndarray) -> float:
        """Factor (>= 1) by which to lengthen a segment so arm steps stay within max_joint_step_deg."""
        steps = np.abs(np.diff(np.vstack([start, targets])[:, :5], axis=0))
        return max(1.0, 1.05 * float(steps.max()) / self.cfg.max_joint_step_deg)

    def joint_move(self, name: str, start: np.ndarray, goal: np.ndarray, seconds: float) -> Segment:
        def build(sec: float) -> np.ndarray:
            return start + min_jerk(self._frames(sec))[:, None] * (goal - start)

        targets = build(seconds)
        factor = self._slowdown(targets, start)
        return Segment(name, targets if factor == 1.0 else build(seconds * factor))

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

        def build(sec: float) -> np.ndarray:
            rows, seed = [], start
            for s in min_jerk(self._frames(sec)):
                arm = self._ik(p0 + s * (p1 - p0), seed, target_xy, tilt_deg)
                seed = np.r_[arm, gripper]
                rows.append(seed)
            return np.array(rows)

        targets = build(seconds)
        factor = self._slowdown(targets, start)
        if factor > 1.0:
            # IK warm-started on a different frame spacing can land on a slightly different path;
            # one more pass if the steps are still too large.
            targets = build(seconds * factor)
            factor2 = self._slowdown(targets, start)
            if factor2 > 1.0:
                targets = build(seconds * factor * factor2)
        return Segment(name, targets)

    def wrist_fixed_line(
        self, name: str, start: np.ndarray, p0: np.ndarray, p1: np.ndarray, gripper: float, seconds: float
    ) -> Segment:
        """Straight TCP line p0 -> p1 moving only pan, shoulder lift and elbow (wrist as in ``start``)."""

        def build(sec: float) -> np.ndarray:
            rows, seed = [], np.deg2rad(start[:5])
            for s in min_jerk(self._frames(sec)):
                p = p0 + s * (p1 - p0)
                seed, err = self.kin.position_ik(p, seed)
                if err > self.cfg.max_ik_error_m:
                    raise ValueError(f"wrist-fixed IK misses {p.round(3)} by {err * 1000:.1f} mm")
                rows.append(np.r_[np.rad2deg(seed), gripper])
            return np.array(rows)

        targets = build(seconds)
        factor = self._slowdown(targets, start)
        if factor > 1.0:
            targets = build(seconds * factor)
        return Segment(name, targets)

    def hold(self, name: str, q: np.ndarray, seconds: float) -> Segment:
        return Segment(name, np.repeat(q[None], self._frames(seconds), axis=0))

    def gripper_move(self, name: str, q: np.ndarray, goal: float, seconds: float) -> Segment:
        g = q.copy()
        g[5] = goal
        return self.joint_move(name, q, g, seconds)

    # ------------------------------------------------------------------ motions

    def ready_pose(self, grasp_point: np.ndarray, gripper: float = GRIPPER_OPEN) -> np.ndarray:
        """Joint pose (sim units) at the pick's ready point for the box at ``grasp_point``, wrist
        already turned: where a place ends when another box is to be picked (user, 2026-12-07)."""
        _, _, _, q_pre, _, q_ready = self._pick_approach(grasp_point, REST_POSE_SIM)
        return np.r_[q_ready[:4], q_pre[4], gripper]

    def _pick_approach(
        self, grasp_point: np.ndarray, start: np.ndarray
    ) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
        """Grasp tilt, grasp TCP, reach, pregrasp joints, pregrasp TCP and ready joints of a pick."""
        cfg = self.cfg
        xy = grasp_point[:2]
        offset = np.asarray(cfg.grasp_offset_tcp)
        radial = np.r_[xy / np.linalg.norm(xy), 0.0]

        tilt = self.choose_tilt(
            lambda t: [self.tcp_for_centre(grasp_point, offset, start, xy, t)],
            start,
            xy,
            min_tilt=cfg.pick_tilt_deg,
        )
        tcp = self.tcp_for_centre(grasp_point, offset, start, xy, tilt)
        q_grasp = np.r_[self._ik(tcp, start, xy, tilt), GRIPPER_OPEN_PICK]
        reach = None
        for standoff in cfg.pick_standoffs_m:  # longest reach first
            try:
                # Planned backwards from the grasp, which fixes the wrist; the motion runs forward.
                back = self.wrist_fixed_line(
                    "approach", q_grasp, tcp, tcp - standoff * radial, GRIPPER_OPEN_PICK, 1.0
                )
                reach = standoff
                break
            except ValueError:
                continue
        if reach is None:
            raise ValueError(
                f"No wrist-fixed reach of at least {min(cfg.pick_standoffs_m)} m to {tcp.round(3)}"
            )
        q_pre = back.targets[-1]
        pre = tcp - reach * radial
        # A point at least ready_z_m high behind the box: swinging straight from the rest pose to a
        # low pregrasp drove the gripper into the table and jammed the arm (sim, 2026-12-07).
        ready = pre.copy()
        ready[2] = max(pre[2], cfg.ready_z_m)
        ready_tilt = self.choose_tilt(lambda t: [ready], q_pre, xy, min_tilt=tilt)  # need not be level
        q_ready = self._ik(ready, q_pre, xy, ready_tilt)
        return tilt, tcp, reach, q_pre, pre, q_ready

    def pick(
        self, grasp_point: np.ndarray, start: np.ndarray = REST_POSE_SIM, task: str = "Pick up the object"
    ) -> Motion:
        """Pick the box whose body centre is at ``grasp_point`` (URDF base frame, m).

        ``start``: the rest pose, or the ready pose (``ready_pose``) a previous place ended at.
        """
        cfg = self.cfg
        start = np.asarray(start, dtype=float)
        offset = np.asarray(cfg.grasp_offset_tcp)
        tilt, tcp, reach, q_pre, pre, q_ready = self._pick_approach(grasp_point, start)
        m = Motion(task)
        m.segments.append(self.hold("start", start, cfg.hold_s))
        # To the ready point, wrist roll and gripper unchanged; turn the wrist there (turning it low
        # would sweep the camera mount through the riser), then down to the pregrasp and open.
        q = start
        ready_joints = np.r_[q_ready[:4], start[4:6]]
        if np.abs(ready_joints - start).max() > 1.0:  # not already there
            m.segments.append(self.joint_move("to_ready", start, ready_joints, cfg.transit_s))
            q = m.segments[-1].targets[-1]
        q = self.turn_wrist(m, q, q_pre[4])
        m.segments.append(self.joint_move("to_pregrasp", q, np.r_[q_pre[:5], q[5]], cfg.lift_s))
        m.segments.append(
            self.gripper_move("open", m.segments[-1].targets[-1], GRIPPER_OPEN_PICK, cfg.grip_s)
        )
        approach_s = cfg.approach_s * max(1.0, reach / 0.06)
        m.segments.append(self.wrist_fixed_line("approach", q_pre, pre, tcp, GRIPPER_OPEN_PICK, approach_s))
        q = m.segments[-1].targets[-1]
        # Bring the fixed jaw up to the body before closing, so the closing jaw does not have to push
        # the box (and the stack, held by its grooves) toward the fixed jaw. A stiff simulated arm
        # pushed the box instead of yielding.
        rotation = self.kin.fk(np.deg2rad(q[:5]))[:3, :3]
        tcp_held = tcp + rotation @ (offset - np.asarray(cfg.held_offset_tcp))
        m.segments.append(self.wrist_fixed_line("center", q, tcp, tcp_held, GRIPPER_OPEN_PICK, cfg.grip_s))
        q = m.segments[-1].targets[-1]
        m.segments.append(self.gripper_move("close", q, GRIPPER_CLOSED, cfg.close_s))
        q = m.segments[-1].targets[-1]
        lifted = tcp_held + np.array([0.0, 0.0, cfg.lift_m])
        m.segments.append(self.wrist_fixed_line("lift", q, tcp_held, lifted, GRIPPER_CLOSED, cfg.lift_s))
        m.segments.append(self.hold("lifted", m.segments[-1].targets[-1], cfg.hold_s))
        return m

    def turn_wrist(self, motion: Motion, q: np.ndarray, roll_deg: float) -> np.ndarray:
        """Turn the wrist roll in place (segment "turn") before a transit that changes it a lot.

        Interpolated inside a joint move, a large roll change swings the jaws and the camera mount
        through whatever is in the way. Returns the pose after the turn.
        """
        if abs(roll_deg - q[4]) < 20.0:
            return q
        goal = np.asarray(q, dtype=float).copy()
        goal[4] = roll_deg
        motion.segments.append(self.joint_move("turn", q, goal, self.cfg.grip_s))
        return goal

    def place(
        self,
        box_target: np.ndarray,
        start: np.ndarray,
        task: str,
        rest: np.ndarray = REST_POSE_SIM,
        clear_z: float | None = None,
        offset_tcp: np.ndarray | None = None,
        min_tilt_deg: float | None = None,
        tilt_raise_radius_m: float = 0.0,
    ) -> Motion:
        """Place the held box so its body centre ends at ``box_target`` (URDF base frame, m), then go
        to ``rest`` (sim joint units): the rest pose, or the next pick's ``ready_pose``.

        ``min_tilt_deg``: smallest approach tilt (default ``place_tilt_deg``). The box was gripped
        level, so it tilts with the gripper; the release is raised by ``tilt_raise_radius_m`` *
        sin(tilt) so its lowest edge stays above the resting height.

        ``offset_tcp``: where the held body centre is in the TCP frame; defaults to the planned
        grasp (``MotionConfig.held_offset_tcp``). In simulation pass the offset measured after the
        lift, since the box can shift in the jaws.

        ``clear_z`` (m): lowest TCP height at which the held box passes over everything on the
        table (see ``TaskLayout.clear_tcp_z``). If the start is below it, the box is first lifted
        straight up to it, carried across at that height and lowered straight onto the zone.
        Without it the transit is a plain joint move, which can sweep through the stack.
        """
        cfg = self.cfg
        xy = box_target[:2]
        offset = np.asarray(cfg.held_offset_tcp if offset_tcp is None else offset_tcp)
        start = np.asarray(start, dtype=float)
        radial = np.r_[xy / np.linalg.norm(xy), 0.0]

        def key_points(tilt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Release, hover above it, and the level pull-out point back from it."""
            raise_m = cfg.place_clearance_m + tilt_raise_radius_m * np.sin(np.deg2rad(tilt))
            release = self.tcp_for_centre(box_target, offset, start, xy, tilt) + np.array([0.0, 0.0, raise_m])
            hover = release + np.array([0.0, 0.0, cfg.place_hover_m])
            if clear_z is not None:
                hover[2] = max(hover[2], clear_z)
            return release, hover, release - cfg.standoff_m * radial

        rise = None
        if clear_z is not None:
            p0 = self.kin.fk(np.deg2rad(start[:5]))[:3, 3]
            if p0[2] < clear_z:
                rise = (p0, np.array([p0[0], p0[1], clear_z]))

        first_tilt = cfg.place_tilt_deg if min_tilt_deg is None else min_tilt_deg
        tilt = self.choose_tilt(lambda t: list(key_points(t)), start, xy, min_tilt=first_tilt)
        release, hover, back = key_points(tilt)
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
        m.segments.append(self.joint_move("to_hover", q, q_hover, cfg.carry_s))
        lower_s = cfg.approach_s * max(1.0, (hover[2] - release[2]) / cfg.place_hover_m) ** 0.5
        m.segments.append(self.line("lower", q_hover, hover, release, start[5], lower_s, xy, tilt))
        q = m.segments[-1].targets[-1]
        # Release (user, 2026-12-07): loosen; down by the release clearance, as the box dropped that
        # far and the jaws are then back at their height on the body when gripped (moving out from
        # the release height, a jaw hooked under the lid and pulled the box off); slide the fixed jaw
        # off the body (the reverse of the pick's "center"); open fully; retreat.
        m.segments.append(self.gripper_move("loosen", q, GRIPPER_LOOSE, cfg.release_s))
        q = m.segments[-1].targets[-1]
        low = release - np.array([0.0, 0.0, cfg.place_clearance_m])
        m.segments.append(self.line("down", q, release, low, GRIPPER_LOOSE, cfg.grip_s, xy, tilt))
        q = m.segments[-1].targets[-1]
        rotation = self.kin.fk(np.deg2rad(q[:5]))[:3, :3]
        away = rotation @ (np.asarray(cfg.held_offset_tcp) - np.asarray(cfg.grasp_offset_tcp))
        m.segments.append(self.line("uncenter", q, low, low + away, GRIPPER_LOOSE, cfg.grip_s, xy, tilt))
        q = m.segments[-1].targets[-1]
        m.segments.append(self.gripper_move("open", q, GRIPPER_OPEN, cfg.release_s))
        q = m.segments[-1].targets[-1]
        back = back + away - np.array([0.0, 0.0, cfg.place_clearance_m])
        m.segments.append(self.line("retreat", q, low + away, back, GRIPPER_OPEN, cfg.retreat_s, xy, tilt))
        q = m.segments[-1].targets[-1]
        if clear_z is not None and back[2] < clear_z:
            # Up before the joint move to rest, which would otherwise swing low past the piles. A
            # joint move (nothing is held): the 5-DOF arm cannot always keep a straight vertical line
            # within max_ik_error_m.
            # turn_clear_m higher than clear_z: the wrist turns there, and the jaws and camera mount
            # swing out about 8 cm from the TCP; at clear_z they knocked over the stack (2026-12-07).
            top = np.array([back[0], back[1], clear_z + cfg.turn_clear_m])
            up_tilt = self.choose_tilt(lambda t: [top], q, back[:2])
            q_top = np.r_[self._ik(top, q, back[:2], up_tilt), GRIPPER_OPEN]
            m.segments.append(self.joint_move("clear", q, q_top, cfg.lift_s))
            q = q_top
        # Ends at ``rest``: the rest pose, or the next pick's ready pose (``ready_pose``).
        rest = np.asarray(rest, dtype=float)
        name = "rest" if np.allclose(rest, REST_POSE_SIM) else "ready"
        q = self.turn_wrist(m, q, rest[4])
        m.segments.append(self.joint_move(f"to_{name}", q, rest, cfg.transit_s))
        m.segments.append(self.hold(name, rest, cfg.hold_s))
        return m

    def stroke_top(
        self, q_bottom: np.ndarray, height_m: float, iterations: int = 50, tol_m: float = 1e-4
    ) -> np.ndarray:
        """Joint targets (real units) raising the TCP ``height_m`` straight up from ``q_bottom``,
        changing only shoulder lift and elbow (as ``solve_stroke_top`` on the real robot)."""
        idx = [1, 2]
        q = np.deg2rad(np.asarray(q_bottom[:5], dtype=float))
        target = self.kin.fk(q)[:3, 3] + np.array([0.0, 0.0, height_m])
        err = np.inf
        for _ in range(iterations):
            p = self.kin.fk(q)[:3, 3]
            residual = target - p
            err = float(np.linalg.norm(residual))
            if err < tol_m:
                break
            jac = np.empty((3, len(idx)))
            for c, i in enumerate(idx):
                dq = q.copy()
                dq[i] += 1e-6
                jac[:, c] = (self.kin.fk(dq)[:3, 3] - p) / 1e-6
            q[idx] += np.linalg.lstsq(jac, residual, rcond=None)[0]
        if err >= tol_m:
            raise ValueError(f"stroke IK did not converge ({err * 1000:.2f} mm)")
        return np.r_[np.rad2deg(q), q_bottom[5]]

    def weigh(self, q_bottom: np.ndarray, cfg: WeighConfig) -> Segment:
        """The weighing strokes at ``q_bottom``, frame by frame as ``build_stroke_trajectory`` on the
        real robot (fixed timing: it is a program, not a teleoperated motion)."""
        fps = self.cfg.fps
        bottom = np.asarray(q_bottom, dtype=float)
        top = self.stroke_top(bottom, cfg.stroke_height_m)
        n_hold = int(round(cfg.hold_s * fps))
        n_move = max(2, int(round(cfg.stroke_duration_s * fps)))
        ramp = np.linspace(0.0, 1.0, n_move + 1)[1:]  # constant joint velocity, ends at the target
        rows = [bottom] * int(round(cfg.warmup_s * fps))
        for _ in range(cfg.n_strokes):
            for a, b in ((bottom, top), (top, bottom)):
                rows += [a] * n_hold
                rows += [a + s * (b - a) for s in ramp]
        rows += [bottom] * n_hold
        return Segment("weigh", np.array(rows))

    def program_move(
        self, start: np.ndarray, goal: np.ndarray, speed_deg_s: float = 20.0, ramp_s: float = 0.3
    ) -> Segment:
        """Straight joint-space move at a bounded speed, as ``move_joints_linear`` on the real robot,
        with ``ramp_s`` of acceleration and deceleration.

        On the robot this is the program's move to the weighing pose. The ramps stand in
        for the servos' acceleration limit: starting at full speed at once flung a held box out of
        the jaws in simulation (2026-12-07).
        """
        distance = float(np.max(np.abs(goal - start)))
        cruise_s = distance / speed_deg_s
        total_s = cruise_s + ramp_s  # trapezoid: same peak speed, ramp_s / 2 longer at each end
        n = max(2, int(np.ceil(total_s * self.cfg.fps)))
        t = np.arange(1, n + 1) / n * total_s
        ramp = min(ramp_s, total_s / 2)
        peak = 1.0 / (total_s - ramp)  # fraction of the move per second at full speed
        s = np.where(
            t < ramp,
            0.5 * peak / ramp * t**2,
            np.where(
                t > total_s - ramp,
                1.0 - 0.5 * peak / ramp * (total_s - t) ** 2,
                peak * (t - ramp / 2),
            ),
        )
        return Segment("program_to_weigh", start + s[:, None] * (goal - start))
