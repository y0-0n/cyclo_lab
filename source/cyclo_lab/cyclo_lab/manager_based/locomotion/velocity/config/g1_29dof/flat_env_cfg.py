# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import MjcfFileCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.core.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg

from cyclo_lab.assets.robots import CYCLO_LAB_ASSETS_DATA_DIR


G1_MJCF = Path(CYCLO_LAB_ASSETS_DATA_DIR).parent / "cyclo_lab/assets/yb/unitree_g1/g1_29dof.xml"

# Solver effort limits mirror the motor limits declared in the MJCF.
LEG_AND_WAIST_EFFORT_LIMITS = {
    ".*_hip_.*_joint": 88.0,
    ".*_knee_joint": 139.0,
    "waist_yaw_joint": 88.0,
    "waist_(roll|pitch)_joint": 50.0,
}
ARM_EFFORT_LIMITS = {
    ".*_shoulder_.*_joint": 25.0,
    ".*_elbow_joint": 25.0,
    ".*_wrist_roll_joint": 25.0,
    ".*_wrist_(pitch|yaw)_joint": 5.0,
}


@configclass
class G129DoFFlatEnvCfg(G1FlatEnvCfg):
    """Track base velocity on flat ground using the local 29-joint G1."""

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics.default = self.sim.physics.isaacsim_physx
        self.scene.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=MjcfFileCfg(
                asset_path=str(G1_MJCF),
                fix_base=False,
                activate_contact_sensors=True,
                articulation_props=PhysxArticulationCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.79),
                joint_pos={
                    ".*_hip_pitch_joint": -0.20,
                    ".*_knee_joint": 0.42,
                    ".*_ankle_pitch_joint": -0.23,
                    ".*_elbow_joint": 0.87,
                    "left_shoulder_roll_joint": 0.16,
                    "right_shoulder_roll_joint": -0.16,
                    ".*_shoulder_pitch_joint": 0.35,
                },
            ),
            soft_joint_pos_limit_factor=0.9,
            actuators={
                "legs_and_waist": ImplicitActuatorCfg(
                    joint_names_expr=list(LEG_AND_WAIST_EFFORT_LIMITS),
                    joint_effort_limit=LEG_AND_WAIST_EFFORT_LIMITS.copy(),
                    stiffness=60.0,
                    damping=5.0,
                ),
                "ankles": ImplicitActuatorCfg(
                    joint_names_expr=[".*_ankle_(roll|pitch)_joint"],
                    joint_effort_limit=50.0,
                    stiffness=20.0,
                    damping=2.0,
                ),
                "arms": ImplicitActuatorCfg(
                    joint_names_expr=list(ARM_EFFORT_LIMITS),
                    joint_effort_limit=ARM_EFFORT_LIMITS.copy(),
                    stiffness=15.0,
                    damping=1.5,
                ),
            },
        )

        self.actions.joint_pos.scale = 0.25
        # These inherited rewards reference the stock G1's hand and torso joints.
        self.rewards.joint_deviation_fingers = None
        self.rewards.joint_deviation_arms.params["asset_cfg"].joint_names = [".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"]
        self.rewards.joint_deviation_torso.params["asset_cfg"].joint_names = "waist_.*"
