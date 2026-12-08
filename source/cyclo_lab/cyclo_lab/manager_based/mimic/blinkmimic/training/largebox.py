# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""State collection and joint robot/largebox dynamics for Isaac BlinkMimic."""

import torch

from cyclo_lab.manager_based.mimic._shared.motion_bridge import IsaacMotion, IsaacMotionBridge, generalized_state, wxyz
from cyclo_lab.utils.k1_kinematics import UrdfKinematics

from ..core.buffer import ReplayBuffer
from ..core.mdp import MDP
from ..core.networks import RunningNorm, WorldModel, mlp, run_mlp
from ..core.rotations import mat_to_quat, mv3, quat_to_mat, so3_exp, yaw_mat
from ..largebox_tracking import BOX_FEATURE_SIZE, box_features, box_tracking_score

BOX_STATE_SIZE = 13
# BlinkMimic's replay codec uses two equally wide vector slots. Keep the
# original six-tensor interface and append pose to q, and twist plus padding
# to qd. Strip these payloads before evaluating robot-only MDP functions.
BOX_SLOT_SIZE = 7
BOX_INCREMENT_SIZE = 12
BOX_ERROR_FLOOR = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3


def generalized_state_with_box(env):
    box = env.scene["largebox"].data
    return torch.cat((
        generalized_state(env),
        box.root_link_pos_w.torch - env.scene.env_origins,
        wxyz(box.root_link_quat_w.torch),
        box.root_link_lin_vel_w.torch,
        box.root_link_ang_vel_w.torch,
    ), dim=-1)


def pack_state(robot, box):
    p, R, v, w = box
    padding = torch.zeros_like(v[..., :1])
    return (
        *robot[:4],
        torch.cat((robot[4], p, mat_to_quat(R)), dim=-1),
        torch.cat((robot[5], v, w, padding), dim=-1),
    )


def split_state(state):
    q, qd = state[4:]
    pose, twist = q[..., -BOX_SLOT_SIZE:], qd[..., -BOX_SLOT_SIZE:]
    robot = (*state[:4], q[..., :-BOX_SLOT_SIZE], qd[..., :-BOX_SLOT_SIZE])
    box = (pose[..., :3], quat_to_mat(pose[..., 3:]), twist[..., :3], twist[..., 3:6])
    return robot, box


def box_generalized_state(x):
    return x[..., :3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13]


class G1Kinematics(UrdfKinematics):
    """Use the shared differentiable chain with transforms from the G1 MJCF."""

    def __init__(self, path, joint_names, body_names, device):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(path))
        indices = {name: i for i, name in enumerate(joint_names)}
        self.body_names = list(body_names)
        self.joint_names = list(joint_names)
        self.edges = []
        if model.body(1).name != "pelvis" or model.body_jntnum[1] != 1:
            raise ValueError("Expected a free-floating G1 pelvis")
        for body in range(2, model.nbody):
            name = model.body(body).name
            parent = model.body(int(model.body_parentid[body])).name
            count = model.body_jntnum[body]
            index = None
            axis = (1, 0, 0)
            if count:
                joint = model.joint(int(model.body_jntadr[body]))
                if count != 1 or joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE or joint.pos.any():
                    raise ValueError(f"Unsupported G1 joint transform on {name}")
                index = indices[joint.name]
                axis = joint.axis
            constants = tuple(
                torch.as_tensor(value, dtype=torch.float32, device=device)
                for value in (model.body_pos[body], model.body_quat[body], axis)
            )
            self.edges.append((parent, name, index, *constants))


class LargeboxMotionBridge(IsaacMotionBridge):
    def __init__(self, env):
        self.env = env.unwrapped
        self.device = self.env.device
        self.scene = self.env.scene
        self.robot = self.scene["robot"]
        self.num_actions = self.robot.num_joints
        if self.num_actions != 29:
            raise ValueError("G1 largebox tracking expects 29 articulated joints")
        command = self.env.command_manager.get_term("reference_trajectory")
        self.fk = G1Kinematics(self.robot.cfg.spawn.asset_path, self.robot.joint_names, command.cfg.body_names, self.device)
        self.motion = IsaacMotion(self.env, self.fk)
        self.motion_contract = self.motion.contract
        ref = command.reference
        self.motion.object_state = (
            ref.object_pos_w, quat_to_mat(wxyz(ref.object_quat_w)), ref.object_lin_vel_w, ref.object_ang_vel_w,
        )
        self.step_dt = self.env.step_dt
        self.anchor_index = 0
        self.anchor_pos_threshold = self.env.cfg.terminations.anchor_height.params["threshold"]
        self.anchor_ori_threshold = self.env.cfg.terminations.anchor_ori.params["threshold"]

    def generalized_state(self):
        return generalized_state_with_box(self.env)


class LargeboxMDP(MDP):
    """Extend the robot MDP with box observations and a shared tracking score."""

    def __init__(self, *args, box_reward_weight, step_dt, **kwargs):
        super().__init__(*args, **kwargs)
        self.obs_dim += BOX_FEATURE_SIZE
        self.critic_extra += BOX_FEATURE_SIZE
        self.obs_noise = torch.cat((self.obs_noise, self.obs_noise.new_zeros(BOX_FEATURE_SIZE)))
        self.obs_scale = torch.cat((self.obs_scale, self.obs_scale.new_ones(BOX_FEATURE_SIZE)))
        self.box_reward_scale = box_reward_weight * step_dt

    def obs(self, state, action_previous, xi, frame):
        robot, box = split_state(state)
        return torch.cat((super().obs(robot, action_previous, xi, frame), box_features(*robot[:2], box)), -1)

    def reward(self, state, frame, action, previous, terms=False, w_contact=0.0):
        robot, box = split_state(state)
        base = super().reward(robot, frame, action, previous, terms=terms, w_contact=w_contact)
        target = tuple(value[frame] for value in self.motion.object_state)
        score = self.box_reward_scale * box_tracking_score(box, target)
        if terms:
            return base[0] + score, {**base[1], "object_tracking": score}
        return base + score

    def critic_features(self, state, frame, xi):
        robot, box = split_state(state)
        return torch.cat((super().critic_features(robot, frame, xi), box_features(*robot[:2], box)), -1)


class LargeboxReplayBuffer(ReplayBuffer):
    def __init__(self, steps, envs, device, joints, context):
        super().__init__(steps, envs, device, joints, context)
        for key in ("s", "s1"):
            width, dtype = self.fields[key]
            width += 2 * BOX_SLOT_SIZE
            self.fields[key] = (width, dtype)
            self.data[key] = torch.zeros((steps, envs, width), dtype=dtype, device=device)

    def sample_windows(self, B, k):
        window = super().sample_windows(B, k)
        # Missing/invalid terminal targets are stored as NaN. Replace them
        # before computing rotation errors, then mask them out of the loss.
        valid = torch.isfinite(window["s1"]).all(dim=-1)
        window["s1"] = torch.where(valid[..., None], window["s1"], window["s"])
        window["mask"] *= valid
        return window


def as_free_body(box, empty):
    return (*box, empty, empty)


class LargeboxWorldModel(WorldModel):
    """Predict robot and rigid-body increments from one action-conditioned model."""

    def __init__(self, num_j, xi_dim, *, hidden, structured, dt):
        # Initialize the shared baseline before replacing its input/output head.
        super().__init__(num_j, xi_dim, hidden=(), structured=structured, dt=dt)
        self.in_dim += BOX_FEATURE_SIZE
        self.out_dim += BOX_INCREMENT_SIZE
        self.net = mlp(self.in_dim, list(hidden), self.out_dim, act=torch.nn.SiLU, layer_norm=True)
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)

    def inputs(self, state, action, previous, context):
        robot, box = split_state(state)
        features = box_features(*robot[:2], box)
        return torch.cat((super().inputs(robot, action, previous, context), features), dim=-1)

    def increments(self, state, next_state):
        robot, box = split_state(state)
        next_robot, next_box = split_state(next_state)
        empty = robot[4][..., :0]
        return torch.cat((
            WorldModel.increments(robot, next_robot),
            WorldModel.increments(as_free_body(box, empty), as_free_body(next_box, empty)),
        ), dim=-1)

    def targets(self, state, next_state):
        inc = self.increments(state, next_state)
        if not self.structured:
            return inc
        robot, _ = split_state(state)
        target, _ = split_state(next_state)
        drift_p, drift_R, drift_q = self._drift(robot, target[2], target[3], target[5])
        dp, dR, dv, dw, dq, dqd, box = inc.split((3, 3, 3, 3, self.num_j, self.num_j, BOX_INCREMENT_SIZE), -1)
        return torch.cat((dp - drift_p, dR - drift_R, dv, dw, dq - drift_q, dqd, box), dim=-1)

    def step_c(self, state, action, previous, context):
        features = self.in_norm(self.inputs(state, action, previous, context))
        output = run_mlp(self.net, features) * self.out_norm.std() + self.out_norm.mean
        robot, (p, R, v, w) = split_state(state)
        robot = super().integrate(robot, output[..., :-BOX_INCREMENT_SIZE])
        dp, dR, dv, dw = output[..., -BOX_INCREMENT_SIZE:].split(3, -1)
        box = (p + mv3(yaw_mat(R), dp), R @ so3_exp(dR), v + mv3(R, dv), w + mv3(R, dw))
        return pack_state(robot, box), None

    @staticmethod
    def state_error(predicted, target):
        robot, box = split_state(predicted)
        target_robot, target_box = split_state(target)
        empty = robot[4][..., :0]
        return torch.cat((
            WorldModel.state_error(robot, target_robot),
            WorldModel.state_error(as_free_body(box, empty), as_free_body(target_box, empty)),
        ), dim=-1)
