# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Shared largebox features and tracking objective for real and imagined steps."""

import torch

from .core.rotations import mat_to_6d, mv3, quat_to_mat, rot_angle_sq

BOX_FEATURE_SIZE = 15
MAX_BOX_TRACKING_SCORE = 3.0


def box_features(root_pos, root_rotation, box):
    """Encode box position, orientation and world twists in the pelvis frame."""
    pos, rotation, linear_vel, angular_vel = box
    inverse = root_rotation.transpose(-1, -2)
    return torch.cat((
        mv3(inverse, pos - root_pos),
        mat_to_6d(inverse @ rotation),
        mv3(inverse, linear_vel),
        mv3(inverse, angular_vel),
    ), dim=-1)


def box_tracking_score(state, reference):
    """Unscaled tracking reward for a mesh-origin pose and world-frame twist."""
    pos, rotation, linear_vel, angular_vel = state
    target_pos, target_rotation, target_linear_vel, target_angular_vel = reference
    return (
        torch.exp(-(pos - target_pos).square().sum(dim=-1) / 0.15**2)
        + torch.exp(-rot_angle_sq(rotation, target_rotation) / 0.4**2)
        + 0.5 * torch.exp(-(linear_vel - target_linear_vel).square().sum(dim=-1) / 1.0**2)
        + 0.5 * torch.exp(-(angular_vel - target_angular_vel).square().sum(dim=-1) / 3.14**2)
    )


def largebox_tracking_reward(env, command_name):
    """Isaac reward term, evaluated after physics and before the command advances."""
    box = env.scene["largebox"].data
    command = env.command_manager.get_term(command_name)
    f = command.termination_frame_ids
    ref = command.reference
    actual = (
        box.root_link_pos_w.torch - env.scene.env_origins,
        quat_to_mat(box.root_link_quat_w.torch[..., [3, 0, 1, 2]]),
        box.root_link_lin_vel_w.torch,
        box.root_link_ang_vel_w.torch,
    )
    target = (
        ref.object_pos_w[f],
        quat_to_mat(ref.object_quat_w[f][..., [3, 0, 1, 2]]),
        ref.object_lin_vel_w[f],
        ref.object_ang_vel_w[f],
    )
    return box_tracking_score(actual, target)
