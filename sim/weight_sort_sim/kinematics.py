"""SO-101 forward / inverse kinematics in numpy, and the unit conversions between the real robot
and the Isaac Sim model of NVIDIA's Sim-to-Real-SO-101 workshop.

Kinematics come from ``so101_new_calib.urdf`` in this repo. The workshop's robot USD
(``SO-ARM101-USD.usd``, defaultPrim ``/so101_new_calib``) was built from the same URDF; comparing
the joint frames (2026-12-06):

- shoulder_lift ... gripper: identical positions and rotations, except wrist_roll, where the URDF
  has an extra 0.0487 rad (2.79 deg) tilt that the USD does not (about 5 mm at the TCP).
  ``Kinematics(model="usd")`` drops it so plans executed in Isaac Sim land where intended.
- the base body differs from ``base_link`` by a fixed transform (``USD_BASE_FROM_URDF_BASE``);
  joint angles are unaffected.

Joint angles: the real robot reports calibrated degrees (``use_degrees=True``) and the force
estimator already uses ``deg2rad`` of them as URDF angles, so arm joints map as
``sim_rad = deg2rad(real_deg)``. The gripper is reported 0-100; the workshop maps it linearly onto
the USD jaw range -10..100 deg. That gripper mapping is NVIDIA's assumption, not measured here:
check it against the real "holding a box" value (E033: about 28-32).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
MOTORS = ARM_JOINTS + ["gripper"]
SIM_JOINT_NAMES = {
    "shoulder_pan": "Rotation",
    "shoulder_lift": "Pitch",
    "elbow_flex": "Elbow",
    "wrist_flex": "Wrist_Pitch",
    "wrist_roll": "Wrist_Roll",
    "gripper": "Jaw",
}
GRIPPER_SIM_DEG_RANGE = (-10.0, 100.0)  # workshop: real 0..100 -> USD jaw -10..100 deg

REPO_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = REPO_ROOT / "src/lerobot/robots/so_follower/SOARM101/SO101/so101_new_calib.urdf"

# shoulder_pan joint frame in the USD base body (localPos0 / localRot0 of /so101_new_calib/joints/Rotation)
_USD_PAN_POS = np.array([0.0207909, -0.0230745, 0.0948817])
_USD_PAN_QUAT_WXYZ = np.array([-8.963205e-7, 0.7071055, 0.7071081, -8.963237e-7])

# Extra IK start points (rad): arm reaching forward at low, middle and high height. The wrist roll
# entry is replaced by the requested roll in Kinematics.ik.
IK_SEEDS = [
    np.deg2rad(np.array(q)) for q in ([0, 40, 60, -85, 90], [0, -30, 85, -40, 90], [0, -65, 75, 10, 90])
]

# Rest pose of orange_robot (start of the E033 pick episodes), real units.
REST_POSE_REAL = np.array([-8.5, -101.5, 96.8, 79.3, 86.5, 0.4])
# Rest pose used in simulation: elbow 10 deg less bent. With the real pose the URDF puts the jaw tip
# 1.6 cm below the table (real and sim calibrations differ), so the arm started pressed into the
# table and at random jammed there; in sim it settled at about elbow -9 deg anyway.
REST_POSE_SIM = REST_POSE_REAL + np.array([0.0, 0.0, -10.0, 0.0, 0.0, 0.0])


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll),
        np.sin(roll),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw),
        np.sin(yaw),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def quat_wxyz_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return transform(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.zeros(3))


@dataclass(frozen=True)
class _Joint:
    name: str
    origin: np.ndarray  # (4, 4) parent link -> joint frame at angle 0
    lower: float
    upper: float


def _parse_chain(urdf_path: Path, model: str) -> tuple[list[_Joint], np.ndarray]:
    """Revolute arm joints base_link -> gripper_link, and the fixed gripper_link -> TCP transform."""
    root = ET.parse(urdf_path).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}

    def origin(j: ET.Element, drop_tilt: bool = False) -> np.ndarray:
        o = j.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz").split()])
        rpy = [float(v) for v in o.get("rpy").split()]
        if drop_tilt:
            rpy[1] = 0.0
        return transform(rpy_matrix(*rpy), xyz)

    chain = []
    for name in ARM_JOINTS:
        j = joints[name]
        limit = j.find("limit")
        chain.append(
            _Joint(
                name,
                origin(j, drop_tilt=(model == "usd" and name == "wrist_roll")),
                float(limit.get("lower")),
                float(limit.get("upper")),
            )
        )
    return chain, origin(joints["gripper_frame_joint"])


def _usd_base_from_urdf_base(urdf_path: Path) -> np.ndarray:
    """Fixed transform from the URDF base_link frame to the USD base body frame (4, 4)."""
    root = ET.parse(urdf_path).getroot()
    pan = next(j for j in root.findall("joint") if j.get("name") == "shoulder_pan").find("origin")
    urdf_pan = transform(
        rpy_matrix(*[float(v) for v in pan.get("rpy").split()]),
        np.array([float(v) for v in pan.get("xyz").split()]),
    )
    usd_pan = transform(quat_wxyz_matrix(_USD_PAN_QUAT_WXYZ), _USD_PAN_POS)
    return usd_pan @ np.linalg.inv(urdf_pan)


class Kinematics:
    """FK / IK of the SO-101 arm (5 joints) to the TCP ``gripper_frame_link``.

    Angles in rad, positions in m, all in the URDF ``base_link`` frame. The TCP z axis is the
    approach direction (pointing out of the fingers).

    Args:
        model: ``"urdf"`` (as in the repo URDF) or ``"usd"`` (matches the workshop's Isaac Sim robot).
    """

    def __init__(self, model: str = "urdf", urdf_path: Path = URDF_PATH):
        if model not in ("urdf", "usd"):
            raise ValueError("model must be 'urdf' or 'usd'")
        self.model = model
        self.chain, self.tcp_offset = _parse_chain(urdf_path, model)
        self.lower = np.array([j.lower for j in self.chain])
        self.upper = np.array([j.upper for j in self.chain])
        self.usd_base_from_urdf_base = _usd_base_from_urdf_base(urdf_path)

    def frames(self, q: np.ndarray) -> list[np.ndarray]:
        """Poses (4, 4) of each joint frame after its rotation, then the TCP; len 6."""
        t = np.eye(4)
        out = []
        for joint, angle in zip(self.chain, q[:5], strict=True):
            t = t @ joint.origin @ _rot_z(angle)
            out.append(t.copy())
        out.append(t @ self.tcp_offset)
        return out

    def fk(self, q: np.ndarray) -> np.ndarray:
        """TCP pose (4, 4) for arm angles ``q`` (5,) rad."""
        return self.frames(q)[-1]

    def ik(
        self,
        position: np.ndarray,
        approach: np.ndarray,
        roll: float,
        q_seed: np.ndarray,
        roll_weight: float = 0.03,
        tilt_weight: float = 0.3,
        heading_weight: float = 0.02,
        iterations: int = 200,
    ) -> tuple[np.ndarray, float, float]:
        """Arm angles placing the TCP at ``position`` with its z axis close to ``approach``.

        Five joints cannot meet position (3) + approach (2) + wrist roll (1) exactly. The TCP sits
        about 8 mm off the wrist-roll axis, so with the roll held near ``roll`` (rad) the position
        is met by turning the approach slightly sideways: the tilt (vertical part of ``approach``)
        is weighted by ``tilt_weight``, the horizontal heading only by ``heading_weight``.
        Damped least squares with a numerical Jacobian, clamped to the joint limits, started from
        ``q_seed`` and from ``IK_SEEDS``; the best result is returned.

        Returns:
            q (5,) rad, position error (m), approach error (rad).
        """
        target_axis = np.asarray(approach, dtype=float) / np.linalg.norm(approach)

        def residual(q: np.ndarray) -> np.ndarray:
            pose = self.fk(q)
            axis = pose[:3, 2]
            return np.concatenate(
                [
                    pose[:3, 3] - position,
                    [tilt_weight * (axis[2] - target_axis[2])],
                    heading_weight * (axis[:2] - target_axis[:2]),
                    [roll_weight * (q[4] - roll)],
                ]
            )

        best = None
        for seed in [np.asarray(q_seed, dtype=float), *(np.r_[s[:4], roll] for s in IK_SEEDS)]:
            q = self._solve(residual, seed, iterations)
            cost = float(np.linalg.norm(residual(q)))
            if best is None or cost < best[0]:
                best = (cost, q)
        q = best[1]
        pose = self.fk(q)
        pos_err = float(np.linalg.norm(pose[:3, 3] - position))
        axis_err = float(np.arccos(np.clip(pose[:3, 2] @ target_axis, -1.0, 1.0)))
        return q, pos_err, axis_err

    def position_ik(
        self, position: np.ndarray, q_seed: np.ndarray, iterations: int = 100
    ) -> tuple[np.ndarray, float]:
        """Shoulder pan, shoulder lift and elbow placing the TCP at ``position``; wrist flex and
        wrist roll stay at their ``q_seed`` values (rad), as in a teleoperated reach that keeps the
        wrist still.

        Returns:
            q (5,) rad, position error (m).
        """
        fixed = np.asarray(q_seed, dtype=float)[3:5].copy()

        def residual(q: np.ndarray) -> np.ndarray:
            return np.concatenate([self.fk(q)[:3, 3] - position, 10.0 * (q[3:5] - fixed)])

        q = self._solve(residual, np.asarray(q_seed, dtype=float), iterations)
        q[3:5] = fixed
        return q, float(np.linalg.norm(self.fk(q)[:3, 3] - position))

    def _solve(self, residual, seed: np.ndarray, iterations: int) -> np.ndarray:
        q = np.clip(seed.copy(), self.lower, self.upper)
        damping = 1e-3
        for _ in range(iterations):
            r = residual(q)
            jac = np.empty((r.size, 5))
            for i in range(5):
                dq = np.zeros(5)
                dq[i] = 1e-6
                jac[:, i] = (residual(q + dq) - r) / 1e-6
            step = np.linalg.solve(jac.T @ jac + damping * np.eye(5), -jac.T @ r)
            q_new = np.clip(q + step, self.lower, self.upper)
            if np.linalg.norm(residual(q_new)) < np.linalg.norm(r):
                q, damping = q_new, max(damping * 0.3, 1e-9)
            else:
                damping *= 10.0
            if np.linalg.norm(step) < 1e-10:
                break
        return q


def approach_direction(target_xy: np.ndarray, tilt_down_rad: float) -> np.ndarray:
    """Radial direction from the pan axis towards ``target_xy``, tilted down by ``tilt_down_rad``."""
    radial = np.asarray(target_xy, dtype=float) / np.linalg.norm(target_xy)
    return np.array(
        [np.cos(tilt_down_rad) * radial[0], np.cos(tilt_down_rad) * radial[1], -np.sin(tilt_down_rad)]
    )


# ---------------------------------------------------------------------- real <-> simulation units


def real_to_sim(real: np.ndarray) -> np.ndarray:
    """Real robot units (deg x5, gripper 0-100) -> USD joint angles (rad x6)."""
    real = np.asarray(real, dtype=float)
    lo, hi = GRIPPER_SIM_DEG_RANGE
    jaw_deg = lo + real[..., 5] / 100.0 * (hi - lo)
    return np.concatenate([np.deg2rad(real[..., :5]), np.deg2rad(jaw_deg)[..., None]], axis=-1)


def sim_to_real(sim: np.ndarray) -> np.ndarray:
    """USD joint angles (rad x6) -> real robot units (deg x5, gripper 0-100)."""
    sim = np.asarray(sim, dtype=float)
    lo, hi = GRIPPER_SIM_DEG_RANGE
    gripper = (np.rad2deg(sim[..., 5]) - lo) / (hi - lo) * 100.0
    return np.concatenate([np.rad2deg(sim[..., :5]), gripper[..., None]], axis=-1)
