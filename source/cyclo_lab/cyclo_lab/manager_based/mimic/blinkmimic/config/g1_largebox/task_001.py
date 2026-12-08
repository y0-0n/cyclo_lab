# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Lab scene for the OMOMO G1 largebox clip."""

from pathlib import Path

import isaaclab.sim as sim_utils
import trimesh
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationTermCfg, RewardTermCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxConvexHullCfg

from cyclo_lab.assets.robots import CYCLO_LAB_ASSETS_DATA_DIR
from cyclo_lab.utils.k1_physics import K1PhysicsCfg
from cyclo_lab.utils.motion_paths import resolve_motion_files

from ...._shared.motion_library_env_cfg import (
    MotionLibraryCommandCfg,
    MotionLibraryTerminationsCfg,
    TrackingRewardsCfg,
)
from ....beyondmimic.tracking_env_cfg import ActionsCfg, MySceneCfg
from ...largebox_tracking import largebox_tracking_reward
from ...training.largebox import generalized_state_with_box
from ..k1_rev1.base_env_cfg import BlinkObservationsCfg, TrackingStateCfg
from .reference import LargeboxReferenceCommand

ASSETS = Path(CYCLO_LAB_ASSETS_DATA_DIR).parent / "cyclo_lab" / "assets" / "yb"
MOTION = Path(CYCLO_LAB_ASSETS_DATA_DIR) / "motions/g1/sub10_largebox_024_robot_object.npz"

TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]


@configclass
class G1LargeboxSceneCfg(MySceneCfg):
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.MjcfFileCfg(asset_path=str(ASSETS / "unitree_g1/g1_29dof.xml"), fix_base=False),
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "waist_.*"],
                stiffness=60.0, damping=5.0,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
                stiffness=15.0, damping=1.5,
            ),
        },
    )
    largebox: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Largebox",
        spawn=sim_utils.MeshFileCfg(
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mesh_collision_props=PhysxConvexHullCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.9),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.8, 0.9)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.7, 0.0, 0.5)),
    )
    contact_forces = None


@configclass
class G1LargeboxCommandsCfg:
    reference_trajectory = MotionLibraryCommandCfg(
        class_type=LargeboxReferenceCommand,
        asset_name="robot",
        anchor_body_name="pelvis",
        body_names=TRACKED_BODIES,
        trajectory_file=str(MOTION),
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        reset_joint_position_noise=(0.0, 0.0),
    )


@configclass
class LargeboxTrackingStateCfg(TrackingStateCfg):
    state = ObservationTermCfg(func=generalized_state_with_box)


@configclass
class LargeboxObservationsCfg(BlinkObservationsCfg):
    tracking_state: LargeboxTrackingStateCfg = LargeboxTrackingStateCfg()


@configclass
class LargeboxTrackingRewardsCfg(TrackingRewardsCfg):
    object_tracking = RewardTermCfg(
        func=largebox_tracking_reward, weight=1.0, params={"command_name": "reference_trajectory"},
    )


@configclass
class G1LargeboxEnvCfg(ManagerBasedRLEnvCfg):
    scene: G1LargeboxSceneCfg = G1LargeboxSceneCfg(num_envs=256, env_spacing=3.0)
    observations: LargeboxObservationsCfg = LargeboxObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: G1LargeboxCommandsCfg = G1LargeboxCommandsCfg()
    terminations: MotionLibraryTerminationsCfg = MotionLibraryTerminationsCfg()
    rewards: LargeboxTrackingRewardsCfg = LargeboxTrackingRewardsCfg()
    compute_final_obs: bool = True
    track_largebox: bool = True
    export_sim2real_cfg: bool = False
    foot_contact_z: float = 0.045

    def __post_init__(self):
        # The MJCF importer wraps a free joint as an articulation. Author a
        # single rigid body from the same mesh without recentering its vertices.
        mesh = trimesh.load_mesh(ASSETS / "omomo/assets/omomo/largebox.obj", process=False)
        self.scene.largebox.spawn.mesh = sim_utils.MeshFileCfg.TriangleMeshCfg(
            vertices=mesh.vertices, faces=mesh.faces,
        )
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = K1PhysicsCfg()
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 128
        self.sim.use_newton_actuators = True
        self.actions.joint_pos.scale = 0.25
        self.viewer.eye = (2.2, -3.0, 1.65)
        self.viewer.lookat = (-0.5, 0.0, 0.65)

    def set_motion_paths(self, paths):
        files = resolve_motion_files(paths)
        if len(files) != 1:
            raise ValueError("The G1 largebox environment expects one synchronized motion file")
        self.commands.reference_trajectory.trajectory_file = str(files[0])

    def play_mode(self):
        self.scene.num_envs = 1
        self.commands.reference_trajectory.start_from_zero = True
