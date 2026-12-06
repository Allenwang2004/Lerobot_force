# Built on NVIDIA's Sim-to-Real-SO-101-Workshop (Apache-2.0,
# https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop): the scene, robot, lightbox, cameras and
# render settings come from its ``sim_to_real_so101`` package, which must be installed (it is in
# the workshop's Isaac Lab container).
"""Isaac Lab environment of the stacked-box weight-sorting task.

Import only inside a running Isaac Sim app (after ``AppLauncher``). Everything geometric is
decided in the URDF ``base_link`` frame (``weight_sort_sim.layout``); ``WeightSortScene`` maps it
to the simulation at run time from the robot's base body pose, so no hand-copied world offsets.
"""

from __future__ import annotations

import logging
from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass
from pxr import Usd, UsdGeom
from sim_to_real_so101.tasks.task_env_cfg import SO101TaskEnvCfg, SO101TaskSceneCfg

from .box_usda import write_box_usda
from .kinematics import MOTORS, SIM_JOINT_NAMES, Kinematics, quat_wxyz_matrix, transform
from .layout import TaskLayout

logger = logging.getLogger(__name__)

N_BOXES = 4
FAR_AWAY = (2.0, 2.0, 0.05)  # spawn pose; boxes and riser are placed at reset


def box_cfg(index: int, usd_path: Path) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Box{index}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(usd_path)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(FAR_AWAY[0], FAR_AWAY[1] + 0.1 * index, FAR_AWAY[2])),
    )


@configclass
class WeightSortSceneCfg(SO101TaskSceneCfg):
    riser: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Riser",
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.08, 0.03),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.82)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 1.0, 0.015)),
    )
    box0: RigidObjectCfg = None
    box1: RigidObjectCfg = None
    box2: RigidObjectCfg = None
    box3: RigidObjectCfg = None


def make_env_cfg(layout: TaskLayout, asset_dir: Path) -> SO101TaskEnvCfg:
    """Workshop task env (lightbox, mat, cameras, translucency) plus a riser and four boxes.

    Box ``i`` has mass ``layout.masses_kg[i]``; their order in the stack is set per session.
    """
    cfg = SO101TaskEnvCfg()
    scene = WeightSortSceneCfg()
    for i, mass in enumerate(layout.masses_kg):
        usd = write_box_usda(asset_dir / f"box_{i}_{round(mass * 1000)}g.usda", layout.box, mass)
        setattr(scene, f"box{i}", box_cfg(i, usd))
    rx, ry = layout.riser_size_xy
    scene.riser.spawn.size = (rx, ry, layout.riser_height)
    cfg.scene = scene
    # Sessions are long (4 pick + 4 place + weighing moves); the generator decides when to reset.
    cfg.episode_length_s = 600.0
    # Keep the workshop's camera / light randomisation; the robot colour event stays as configured.
    return cfg


class WeightSortScene:
    """Bridges the planner (URDF base frame, real units) and a running ``ManagerBasedRLEnv``.

    Single environment (index 0).
    """

    def __init__(self, env, layout: TaskLayout, kinematics: Kinematics):
        self.env = env
        self.layout = layout
        self.kin = kinematics
        self.device = env.unwrapped.device
        scene = env.unwrapped.scene
        self.robot = scene["robot"]
        self.boxes = [scene[f"box{i}"] for i in range(N_BOXES)]
        self.riser = scene["riser"]
        self.joint_ids = [self.robot.joint_names.index(SIM_JOINT_NAMES[m]) for m in MOTORS]
        self.base_id = self.robot.find_bodies("base")[0][0]
        self.world_from_urdf = np.eye(4)
        self.update_frames()

    # ------------------------------------------------------------------ frames

    def update_frames(self) -> None:
        """World <- URDF base_link transform, from the base body pose (fixed base, so once is enough)."""
        pos = self.robot.data.body_pos_w[0, self.base_id].cpu().numpy()
        quat = self.robot.data.body_quat_w[0, self.base_id].cpu().numpy()
        world_from_usd_base = transform(quat_wxyz_matrix(quat), pos)
        self.world_from_urdf = world_from_usd_base @ self.kin.usd_base_from_urdf_base

    def to_world(self, p_urdf: np.ndarray) -> np.ndarray:
        return (self.world_from_urdf @ np.r_[p_urdf, 1.0])[:3]

    def to_urdf(self, p_world: np.ndarray) -> np.ndarray:
        return (np.linalg.inv(self.world_from_urdf) @ np.r_[p_world, 1.0])[:3]

    def surface_z_urdf(self, mat_prim_path: str = "/World/envs/env_0/Mat") -> float:
        """Top of the workshop mat in the URDF base frame: the table surface in simulation."""
        stage = self.env.unwrapped.sim.stage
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
        return self.robot.data.joint_pos[0, self.joint_ids].cpu().numpy()

    def box_pose_urdf(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Position (3,) of the box origin (bottom centre) and its z axis (3,), URDF base frame."""
        pos = self.boxes[index].data.root_pos_w[0].cpu().numpy()
        quat = self.boxes[index].data.root_quat_w[0].cpu().numpy()
        r = np.linalg.inv(self.world_from_urdf[:3, :3]) @ quat_wxyz_matrix(quat)
        return self.to_urdf(pos), r[:, 2]

    def tcp_urdf(self) -> np.ndarray:
        """TCP pose (4, 4) in the URDF base frame from the measured joints (model 'usd')."""
        return self.kin.fk(self.joints_sim()[:5])

    # ------------------------------------------------------------------ set-up

    def _yaw_quat_world(self) -> torch.Tensor:
        """Orientation (wxyz) of the URDF base frame's yaw in the world, so boxes sit upright."""
        r = self.world_from_urdf[:3, :3]
        yaw = np.arctan2(r[1, 0], r[0, 0])
        return torch.tensor(
            [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=torch.float32, device=self.device
        )

    def _place(self, obj, p_urdf: np.ndarray) -> None:
        pose = torch.cat(
            [
                torch.tensor(self.to_world(p_urdf), dtype=torch.float32, device=self.device),
                self._yaw_quat_world(),
            ]
        )[None]
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device))

    def set_stack(self, order_top_first: list[int], xy_jitter: np.ndarray | None = None) -> None:
        """Put the riser and the boxes (indices, top first) in their start positions."""
        lay = self.layout
        sx, sy = lay.stack_xy
        self._place(self.riser, np.array([sx, sy, lay.table_z + lay.riser_height / 2]))
        n = len(order_top_first)
        for level, index in enumerate(reversed(order_top_first)):
            jitter = np.zeros(2) if xy_jitter is None else xy_jitter[level]
            p = np.array([sx + jitter[0], sy + jitter[1], lay.box_bottom_z(level, on_riser=True) + 1e-4])
            self._place(self.boxes[index], p)
        assert n == N_BOXES

    def set_joints_real(self, q_real: np.ndarray, sim_from_real) -> None:
        q = torch.tensor(sim_from_real(q_real), dtype=torch.float32, device=self.device)[None]
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self.joint_ids)
