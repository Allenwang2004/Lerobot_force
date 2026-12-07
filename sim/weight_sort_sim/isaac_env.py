# Scene adapted from NVIDIA's Sim-to-Real-SO-101-Workshop (Apache-2.0,
# https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop, source/sim_to_real_so101/): robot USD,
# actuator gains, initial pose, lightbox, mat, camera mounts and render settings. Ported from its
# Isaac Lab 2.3 configs to Isaac Lab 3.0 (Isaac Sim 5.1's RTX renderer crashes on NVIDIA driver
# branches newer than 580). The workshop's assets are loaded from a checkout of that repo.
"""Isaac Lab 3.0 environment of the stacked-box weight-sorting task.

Import only inside a running Isaac Sim app (after ``AppLauncher``). Everything geometric is
decided in the URDF ``base_link`` frame (``weight_sort_sim.layout``); ``WeightSortScene`` maps it
to the simulation at run time from the robot's base body pose, so no hand-copied world offsets.

Isaac Lab 3.0 conventions used here: quaternions are (x, y, z, w); ``.data`` fields are
``ProxyArray`` and are read through ``.torch``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_physx.renderers import IsaacRtxRendererCfg, IsaacRtxRendererGlobalSettingsCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from pxr import Usd, UsdGeom

from .box_usda import write_box_usda
from .kinematics import MOTORS, SIM_JOINT_NAMES, Kinematics, quat_wxyz_matrix, sim_to_real, transform
from .layout import TaskLayout

logger = logging.getLogger(__name__)

N_BOXES = 4
FAR_AWAY = (2.0, 2.0, 0.05)  # spawn pose; boxes and riser are placed at reset
SIM_JOINTS = [SIM_JOINT_NAMES[m] for m in MOTORS]


def quat_xyzw_about_z(deg: float) -> tuple[float, float, float, float]:
    half = np.deg2rad(deg) / 2
    return (0.0, 0.0, float(np.sin(half)), float(np.cos(half)))


def quat_xyzw_about_x(deg: float) -> tuple[float, float, float, float]:
    half = np.deg2rad(deg) / 2
    return (float(np.sin(half)), 0.0, 0.0, float(np.cos(half)))


def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[3], q[0], q[1], q[2]])


def matrix_quat_xyzw(r: np.ndarray) -> np.ndarray:
    """Unit quaternion (x, y, z, w) of a rotation matrix (3, 3)."""
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


# Workshop task_env_cfg.py render settings (translucent boxes need them).
RENDERER = IsaacRtxRendererCfg(
    global_settings=IsaacRtxRendererGlobalSettingsCfg(
        enable_translucency=True,
        enable_reflections=True,
        carb_settings={
            "rtx.translucency.reflectAtAllBounce": True,
            "rtx.translucency.sampleRoughness": True,
            "rtx.translucency.reflectionThroughputThreshold": 0.05,
            "rtx.translucency.maxRefractionBounces": 5,
            "rtx.raytracing.fractionalCutoutOpacity": True,
        },
    )
)


# Assumed, not measured (the real follower is torque-limited). 2.0 squeezed the round body out toward
# the jaw tips at the grasp (sim, 2026-12-07).
GRIPPER_EFFORT_NM = 1.0
# Mass factor for stack boxes held in place during a pick (WeightSortScene.pin): 30-50 g -> 3-5 kg,
# which the 1 N*m gripper can neither push nor squeeze out.
PIN_MASS_FACTOR = 100.0


# Anti-slip pads on both jaws, as on the real gripper: effective friction of a jaw-box contact.
# ASSUMED values for rubber on polypropylene, not measured. Box-table and box-box contacts keep the
# boxes' own lower friction (box_usda.py).
JAW_PAD_STATIC_FRICTION = 1.2
JAW_PAD_DYNAMIC_FRICTION = 1.0


def robot_cfg(asset_dir: Path, gripper_effort_nm: float = GRIPPER_EFFORT_NM) -> ArticulationCfg:
    """Workshop assets/so101.py SO101_CFG: same USD, gains and initial pose."""

    def act(joint: str, stiffness: float, damping: float, effort: float = 30.0) -> ImplicitActuatorCfg:
        return ImplicitActuatorCfg(
            joint_names_expr=[joint], effort_limit_sim=effort, stiffness=stiffness, damping=damping
        )

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(asset_dir / "usd/SO-ARM101-USD.usd"),
            activate_contact_sensors=True,  # jaw contact sensors (WeightSortSceneCfg)
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=5.0
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "Rotation": -0.2736,
                "Pitch": -0.6109,
                "Elbow": -0.0745,
                "Wrist_Pitch": 1.5148,
                "Wrist_Roll": -1.6034,
                "Jaw": -0.1465,
            },
            pos=(-0.05, 0.0, 0.0),
            rot=quat_xyzw_about_z(90.0),
        ),
        actuators={
            "rotation": act("Rotation", 55, 0.7),
            "pitch": act("Pitch", 30, 0.8),
            "elbow": act("Elbow", 25, 0.7),
            "wrist_pitch": act("Wrist_Pitch", 12, 0.5),
            "wrist_roll": act("Wrist_Roll", 7, 0.5),
            # Workshop: effort 30 N m, effectively unlimited; closing on a box it then drove the jaw
            # into the box. The real follower limits the gripper to 50 % torque and 25 % when
            # overloaded (so_follower.py), on an STS3215 of roughly 2-3 N m stall: about 1 N m here.
            "gripper": act("Jaw", 4, 0.3, effort=gripper_effort_nm),
        },
    )


def camera_cfg(prim_path: str, spawn: bool, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)) -> CameraCfg:
    """Workshop task_env_cfg.py camera_object: 640x480 pinhole, focal 13.5 (a tenth of real)."""
    return CameraCfg(
        prim_path=prim_path,
        update_period=0.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            projection_type="pinhole", f_stop=100, focal_length=13.5, focus_distance=0.05
        )
        if spawn
        else None,
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="opengl"),
        renderer_cfg=RENDERER,
    )


def box_cfg(index: int, usd_path: Path) -> RigidObjectCfg:
    """A box: more solver iterations and a small contact offset, so it is not pushed into the jaws."""
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Box{index}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(FAR_AWAY[0], FAR_AWAY[1] + 0.1 * index, FAR_AWAY[2])),
    )


@configclass
class WeightSortSceneCfg(InteractiveSceneCfg):
    env_spacing: float = 4.0
    num_envs: int = 1
    robot: ArticulationCfg = None
    lightstudio: AssetBaseCfg = None
    lightbox_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/LightStudio/LightBox/RectLight")
    mat: AssetBaseCfg = None
    riser: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Riser",
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.08, 0.03),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.82)),
            # The real stack's bottom box is fixed / on an anti-slip pad (user, 2026-12-07): high friction,
            # combine "max" so it applies to the box-riser contact. Value assumed, not measured.
            physics_material=PhysxRigidBodyMaterialCfg(
                static_friction=2.0, dynamic_friction=2.0, restitution=0.0, friction_combine_mode="max"
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 1.0, 0.015)),
    )
    box0: RigidObjectCfg = None
    box1: RigidObjectCfg = None
    box2: RigidObjectCfg = None
    box3: RigidObjectCfg = None
    # Contact forces between each jaw and each box (filtered reporting needs one sensing body per sensor).
    contact_fixed_jaw: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Box{i}" for i in range(N_BOXES)],
    )
    contact_moving_jaw: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/jaw",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Box{i}" for i in range(N_BOXES)],
    )
    camera_ego: CameraCfg = None
    camera_external: CameraCfg = None


@configclass
class ActionsCfg:
    joint_positions: mdp.JointPositionActionCfg = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=SIM_JOINTS, scale=1.0, use_default_offset=False, preserve_order=True
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(func=mdp.joint_pos)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class NoTermsCfg:
    """Empty manager config: Isaac Lab 3.0 does not accept None for unused managers."""


@configclass
class WeightSortEnvCfg(ManagerBasedRLEnvCfg):
    scene: WeightSortSceneCfg = WeightSortSceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: NoTermsCfg = NoTermsCfg()
    rewards: NoTermsCfg = NoTermsCfg()
    terminations: NoTermsCfg = NoTermsCfg()

    def __post_init__(self) -> None:
        # Workshop so101_env_cfg.py: 60 Hz control on a 120 Hz physics step.
        self.decimation = 2
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        # Sessions are long (4 pick + 4 place + weighing moves); the generator decides when to reset.
        self.episode_length_s = 600.0


def make_env_cfg(
    layout: TaskLayout,
    workshop_asset_dir: Path,
    box_asset_dir: Path,
    gripper_effort_nm: float = GRIPPER_EFFORT_NM,
) -> WeightSortEnvCfg:
    """Workshop scene (lightbox, mat, robot, cameras) plus a riser and four boxes.

    Box ``i`` has mass ``layout.masses_kg[i]``; their order in the stack is set per session.
    The workshop's lighting / camera randomisation events are not ported yet.
    """
    cfg = WeightSortEnvCfg()
    scene = cfg.scene
    scene.robot = robot_cfg(workshop_asset_dir, gripper_effort_nm)
    scene.lightstudio = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LightStudio",
        spawn=sim_utils.UsdFileCfg(usd_path=str(workshop_asset_dir / "usd/lightbox-simple.usd")),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.1, 0.0, 0.0257)),
    )
    scene.mat = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Mat",
        spawn=sim_utils.UsdFileCfg(usd_path=str(workshop_asset_dir / "usd/mat.usda")),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.22, 0.0, 0.032), rot=quat_xyzw_about_z(90.0)),
    )
    # Wrist camera on the gripper body, as in the workshop (offset, -45 deg about x, OpenGL axes).
    scene.camera_ego = camera_cfg(
        "{ENV_REGEX_NS}/Robot/gripper/gripper_cam",
        spawn=True,
        pos=(-0.005, 0.06, -0.062),
        rot=quat_xyzw_about_x(-45.0),
    )
    # External camera: the RealSense D455 colour camera prim already on the lightbox's mount.
    scene.camera_external = camera_cfg(
        "{ENV_REGEX_NS}/LightStudio/LightBox/camera_mount/rsd455/RSD455/Camera_OmniVision_OV9782_Right",
        spawn=False,
    )
    for i, mass in enumerate(layout.masses_kg):
        usd = write_box_usda(
            box_asset_dir / f"box_{i}_{round(mass * 1000)}g.usda",
            layout.box,
            mass,
            bean_fill=layout.bean_fill_for_mass(mass),
        )
        setattr(scene, f"box{i}", box_cfg(i, usd))
    rx, ry = layout.riser_size_xy
    scene.riser.spawn.size = (rx, ry, layout.riser_height)
    # Same riser under each place zone (2026-12-07).
    for side in ("left", "right"):
        setattr(scene, f"riser_{side}", scene.riser.replace(prim_path=f"{{ENV_REGEX_NS}}/Riser_{side}"))
    return cfg


class WeightSortScene:
    """Bridges the planner (URDF base frame, real units) and a running ``ManagerBasedRLEnv``.

    Single environment (index 0).
    """

    def __init__(self, env, layout: TaskLayout, kinematics: Kinematics):
        self.env = env
        self.layout = layout
        self.kin = kinematics
        self.device = env.device
        scene = env.scene
        self.robot = scene["robot"]
        self.boxes = [scene[f"box{i}"] for i in range(N_BOXES)]
        self.riser = scene["riser"]
        self.zone_risers = {side: scene[f"riser_{side}"] for side in ("left", "right")}
        self.joint_ids = [self.robot.joint_names.index(name) for name in SIM_JOINTS]
        self.base_id = self.robot.find_bodies("base")[0][0]
        self.gripper_id = self.robot.find_bodies("gripper")[0][0]
        # Held box: (index, gripper <- box transform (4, 4)) while attached, else None.
        self.attached: tuple[int, np.ndarray] | None = None
        self.attached_jaw_real = 0.0  # gripper reading (real units) when the box was attached
        self.pinned: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # box -> original (mass, inertia)
        self.world_from_urdf = np.eye(4)
        self.update_frames()

    # ------------------------------------------------------------------ frames

    def update_frames(self) -> None:
        """World <- URDF base_link transform, from the base body pose (fixed base, so once is enough)."""
        pos = self.robot.data.body_pos_w.torch[0, self.base_id].cpu().numpy()
        quat = self.robot.data.body_quat_w.torch[0, self.base_id].cpu().numpy()
        world_from_usd_base = transform(quat_wxyz_matrix(xyzw_to_wxyz(quat)), pos)
        self.world_from_urdf = world_from_usd_base @ self.kin.usd_base_from_urdf_base

    def to_world(self, p_urdf: np.ndarray) -> np.ndarray:
        return (self.world_from_urdf @ np.r_[p_urdf, 1.0])[:3]

    def to_urdf(self, p_world: np.ndarray) -> np.ndarray:
        return (np.linalg.inv(self.world_from_urdf) @ np.r_[p_world, 1.0])[:3]

    def surface_z_urdf(self, mat_prim_path: str = "/World/envs/env_0/Mat") -> float:
        """Top of the workshop mat in the URDF base frame: the table surface in simulation."""
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        box = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            .ComputeWorldBound(stage.GetPrimAtPath(mat_prim_path))
            .ComputeAlignedRange()
        )
        top = np.array(
            [
                0.5 * (box.GetMin()[0] + box.GetMax()[0]),
                0.5 * (box.GetMin()[1] + box.GetMax()[1]),
                box.GetMax()[2],
            ]
        )
        return float(self.to_urdf(top)[2])

    # ------------------------------------------------------------------ state

    def joints_sim(self) -> np.ndarray:
        """Measured joint angles (6,) rad in MOTORS order."""
        return self.robot.data.joint_pos.torch[0, self.joint_ids].cpu().numpy()

    # ------------------------------------------------------------------ held box

    def _world_from_gripper(self) -> np.ndarray:
        pos = self.robot.data.body_pos_w.torch[0, self.gripper_id].cpu().numpy()
        quat = self.robot.data.body_quat_w.torch[0, self.gripper_id].cpu().numpy()
        return transform(quat_wxyz_matrix(xyzw_to_wxyz(quat)), pos)

    def _world_from_box(self, index: int) -> np.ndarray:
        pos = self.boxes[index].data.root_pos_w.torch[0].cpu().numpy()
        quat = self.boxes[index].data.root_quat_w.torch[0].cpu().numpy()
        return transform(quat_wxyz_matrix(xyzw_to_wxyz(quat)), pos)

    def attach(self, index: int) -> None:
        """Hold box ``index`` rigidly at its current pose relative to the gripper until ``detach``.

        In simulation the pivoting jaw slowly squeezes the round body out toward the jaw tips, even
        with the arm still, so a box gripped with real contacts slid out within about a second
        (2026-12-07). Attached (after the lift until the release), the box follows the gripper exactly;
        the grasp and the release are still simulated with contacts. ``jaw_stop`` keeps the jaws on
        the surface meanwhile.
        """
        self.attached = (index, np.linalg.inv(self._world_from_gripper()) @ self._world_from_box(index))
        self.attached_jaw_real = float(self.jaw_real())

    def detach(self) -> None:
        self.attached = None

    def jaw_box_forces(self) -> np.ndarray:
        """Normal contact force magnitudes (2, N_BOXES) N: fixed jaw (row 0) and moving jaw (row 1)
        against each box."""
        rows = []
        for name in ("contact_fixed_jaw", "contact_moving_jaw"):
            matrix = self.env.scene[name].data.normal_force_matrix_w.torch[0, 0]  # (N_BOXES, 3)
            rows.append(torch.linalg.norm(matrix, dim=-1).cpu().numpy())
        return np.stack(rows)

    def jaw_real(self) -> float:
        """Current gripper reading in real units."""
        return float(sim_to_real(self.joints_sim())[5])

    def jaw_stop(self, target_real: np.ndarray) -> np.ndarray:
        """Joint target for the sim: while a box is attached, the jaw is not driven past the reading
        it had when the box was attached. The attached box no longer pushes back, so a closed
        command drove the jaw through the body, and the release then flung the box (2026-12-07).
        The real jaw stops on the box the same way."""
        if self.attached is None:
            return target_real
        out = np.asarray(target_real, dtype=float).copy()
        out[5] = max(out[5], self.attached_jaw_real)
        return out

    def pin(self, indices: list[int]) -> None:
        """Make boxes ``indices`` PIN_MASS_FACTOR times heavier (mass and inertia) until ``unpin``.

        Used on the stack while a box is picked: the real stack keeps its place (grooves, anti-slip
        under the bottom box), but in simulation closing on and lifting the top box dragged the one
        below about 8 mm off its groove, and the pivoting jaw squeezed the gripped box out toward
        the jaw tips (2026-12-07). Heavy, they still collide normally, so the jaws stop on the
        surface; re-posing them every step instead let the jaws pass into the box, which was then
        flung out when released.
        """
        for i in indices:
            if i in self.pinned:
                continue
            data = self.boxes[i].data
            mass, inertia = data.body_mass.torch.clone(), data.body_inertia.torch.clone()
            self.pinned[i] = (mass, inertia)
            self.boxes[i].set_masses_index(masses=mass * PIN_MASS_FACTOR)
            self.boxes[i].set_inertias_index(inertias=inertia * PIN_MASS_FACTOR)

    def unpin(self, indices: list[int] | None = None) -> None:
        """Restore the mass and inertia of pinned boxes ``indices`` (all if None)."""
        for i in list(self.pinned) if indices is None else indices:
            if i not in self.pinned:
                continue
            mass, inertia = self.pinned.pop(i)
            self.boxes[i].set_masses_index(masses=mass)
            self.boxes[i].set_inertias_index(inertias=inertia)

    def follow_attached(self) -> None:
        """Move an attached box to its held pose and the gripper's velocity. Call after each env step."""
        if self.attached is None:
            return
        index, gripper_from_box = self.attached
        world_from_gripper = self._world_from_gripper()
        world_from_box = world_from_gripper @ gripper_from_box
        pose = np.r_[world_from_box[:3, 3], matrix_quat_xyzw(world_from_box[:3, :3])]
        lin = self.robot.data.body_lin_vel_w.torch[0, self.gripper_id].cpu().numpy()
        ang = self.robot.data.body_ang_vel_w.torch[0, self.gripper_id].cpu().numpy()
        lin = lin + np.cross(ang, world_from_box[:3, 3] - world_from_gripper[:3, 3])
        box = self.boxes[index]
        box.write_root_pose_to_sim_index(
            root_pose=torch.tensor(pose, dtype=torch.float32, device=self.device)[None]
        )
        box.write_root_velocity_to_sim_index(
            root_velocity=torch.tensor(np.r_[lin, ang], dtype=torch.float32, device=self.device)[None]
        )

    def box_pose_urdf(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Position (3,) of the box origin (bottom centre) and its z axis (3,), URDF base frame."""
        pos = self.boxes[index].data.root_pos_w.torch[0].cpu().numpy()
        quat = self.boxes[index].data.root_quat_w.torch[0].cpu().numpy()
        r = np.linalg.inv(self.world_from_urdf[:3, :3]) @ quat_wxyz_matrix(xyzw_to_wxyz(quat))
        return self.to_urdf(pos), r[:, 2]

    def tcp_urdf(self) -> np.ndarray:
        """TCP pose (4, 4) in the URDF base frame from the measured joints (model 'usd')."""
        return self.kin.fk(self.joints_sim()[:5])

    def camera_rgb(self, name: str) -> np.ndarray:
        """Latest image (480, 640, 3) uint8 of scene sensor ``name``."""
        return self.env.scene[name].data.output["rgb"].torch[0, ..., :3].cpu().numpy().astype(np.uint8)

    # ------------------------------------------------------------------ set-up

    def _yaw_quat_world(self) -> torch.Tensor:
        """Orientation (xyzw) of the URDF base frame's yaw in the world, so boxes sit upright."""
        r = self.world_from_urdf[:3, :3]
        yaw = np.rad2deg(np.arctan2(r[1, 0], r[0, 0]))
        return torch.tensor(quat_xyzw_about_z(yaw), dtype=torch.float32, device=self.device)

    def _place(self, obj, p_urdf: np.ndarray) -> None:
        pose = torch.cat(
            [
                torch.tensor(self.to_world(p_urdf), dtype=torch.float32, device=self.device),
                self._yaw_quat_world(),
            ]
        )[None]
        obj.write_root_pose_to_sim_index(root_pose=pose)
        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=self.device))

    def set_jaw_pad_friction(self, box_static: float, box_dynamic: float) -> None:
        """Set the gripper and jaw colliders' friction at runtime, so a jaw-box contact has
        JAW_PAD_STATIC/DYNAMIC_FRICTION.

        Through the PhysX tensor API, as Isaac Lab's ``randomize_rigid_body_material`` does. Binding a
        USD material instead needs the instanced collider prims made editable, and the arm then
        jammed at its start pose. PhysX averages the two materials' friction by default, so the pad
        value is ``2 * target - box``.
        """
        import warp as wp

        view = self.robot.root_view
        shapes_per_link = [
            self.robot._physics_sim_view.create_rigid_body_view(path).max_shapes
            for path in view.link_paths[0]
        ]
        if sum(shapes_per_link) != view.max_shapes:
            raise RuntimeError(f"shape count mismatch: {shapes_per_link} vs {view.max_shapes}")
        materials = wp.to_torch(view.get_material_properties()).clone()
        start = 0
        pads = []
        for path, count in zip(view.link_paths[0], shapes_per_link, strict=True):
            if path.rsplit("/", 1)[-1] in ("gripper", "jaw"):
                materials[:, start : start + count, 0] = 2 * JAW_PAD_STATIC_FRICTION - box_static
                materials[:, start : start + count, 1] = 2 * JAW_PAD_DYNAMIC_FRICTION - box_dynamic
                pads.append(path)
            start += count
        if len(pads) != 2:
            raise RuntimeError(f"expected the gripper and jaw links, found {pads}")
        env_ids = torch.arange(materials.shape[0], dtype=torch.int32)
        view.set_material_properties(wp.from_torch(materials.contiguous()), wp.from_torch(env_ids))
        check = wp.to_torch(view.get_material_properties())
        logger.info("jaw pad friction set on %s: %s", pads, check[0, :, :2].tolist())

    def set_robot_color(self, rgb: tuple[float, float, float]) -> None:
        """Arm colour, set as the workshop's ``randomize_robot_color`` does (its 3D-printed material)."""
        import isaaclab.sim as sim_utils

        path = self.robot.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
        shader = sim_utils.find_matching_prims(path + "/Looks/material_a_3d_printed/Shader")[0]
        shader.GetAttribute("inputs:diffuse_color_constant").Set(tuple(float(c) for c in rgb))

    def set_stack(self, order_top_first: list[int], xy_jitter: np.ndarray | None = None) -> None:
        """Put the riser and the boxes (indices, top first) in their start positions."""
        self.detach()
        self.unpin()
        lay = self.layout
        sx, sy = lay.stack_xy
        self._place(self.riser, np.array([sx, sy, lay.table_z + lay.riser_height / 2]))
        for side, riser in self.zone_risers.items():
            zx, zy = lay.zone_xy(side)
            self._place(riser, np.array([zx, zy, lay.table_z + lay.riser_height / 2]))
        if len(order_top_first) != N_BOXES:
            raise ValueError(f"need {N_BOXES} boxes")
        for level, index in enumerate(reversed(order_top_first)):
            jitter = np.zeros(2) if xy_jitter is None else xy_jitter[level]
            p = np.array([sx + jitter[0], sy + jitter[1], lay.box_bottom_z(level, on_riser=True) + 1e-4])
            self._place(self.boxes[index], p)

    def put_in_zone(self, index: int, side: str, level: int) -> None:
        """Put box ``index`` straight onto zone ``side`` at ``level`` (0 = on the riser)."""
        xy = self.layout.zone_xy(side)
        self._place(
            self.boxes[index], np.array([xy[0], xy[1], self.layout.box_bottom_z(level, on_riser=True) + 1e-4])
        )

    def set_joints_real(self, q_real: np.ndarray, sim_from_real) -> None:
        q = torch.tensor(sim_from_real(q_real), dtype=torch.float32, device=self.device)[None]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self.joint_ids)
