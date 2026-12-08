# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Synchronized robot and largebox reference states for environment resets."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from ...._shared.motion_library_command import MotionLibraryCommand
from ....beyondmimic.mdp.commands import ReferenceTrajectoryCommand
from ....beyondmimic.mdp.reference_trajectory import ReferenceTrajectory
from ...core.rotations import quat_slerp


class LargeboxReference(ReferenceTrajectory):
    def __init__(self, path, tracked_body_ids, *, device, joint_names, body_names):
        super().__init__(path, tracked_body_ids, device=device, joint_names=joint_names, body_names=body_names)
        with np.load(path, allow_pickle=False) as clip:
            for name, expected in {
                "object_name": "largebox",
                "quaternion_order": "xyzw",
                "position_reference": "mesh_origin",
                "velocity_reference": "mesh_origin",
            }.items():
                if str(clip[name].item()) != expected:
                    raise ValueError(f"{path}: expected {name}={expected}")
            if not np.allclose(clip["object_scales"], 1.0):
                raise ValueError(f"{path}: expected a unit-scale largebox")
            time = clip["time_s"]
            if self.num_frames < 2 or time.shape != (self.num_frames,) or not np.allclose(
                time, np.arange(self.num_frames) / float(np.asarray(self.fps).item()), rtol=0, atol=1e-8
            ):
                raise ValueError(f"{path}: expected a uniform timeline starting at zero")
            object_state = {}
            for key, width in (("pos", 3), ("quat", 4), ("lin_vel", 3), ("ang_vel", 3)):
                value = clip[f"object_{key}_w"]
                if value.shape != (self.num_frames, width) or not np.isfinite(value).all():
                    raise ValueError(f"{path}: invalid object_{key}_w")
                object_state[key] = torch.as_tensor(value, dtype=torch.float32, device=device)

        # The policy clock is 50 Hz. Use one interpolation grid for both entities.
        target_time = np.arange(int(np.floor(time[-1] * 50 + 1e-8)) + 1) / 50
        if len(target_time) < 2:
            raise ValueError(f"{path}: expected at least two frames on the 50 Hz timeline")
        left = np.searchsorted(time, target_time, side="right").clip(1, len(time) - 1) - 1
        fraction = np.clip((target_time - time[left]) / (time[left + 1] - time[left]), 0, 1)
        lo = torch.as_tensor(left, device=device)
        alpha = torch.as_tensor(fraction, dtype=torch.float32, device=device)

        def linear(value):
            weight = alpha.reshape((-1,) + (1,) * (value.ndim - 1))
            return torch.lerp(value[lo], value[lo + 1], weight)

        for name in (
            "joint_position", "joint_velocity", "_body_position_w",
            "_body_linear_velocity_w", "_body_angular_velocity_w",
        ):
            setattr(self, name, linear(getattr(self, name)))
        body_quat = torch.nn.functional.normalize(self._body_orientation_w, dim=-1)
        self._body_orientation_w = quat_slerp(body_quat[lo], body_quat[lo + 1], alpha[:, None])
        box_quat = object_state["quat"]
        if (box_quat.norm(dim=-1) < 1e-6).any():
            raise ValueError(f"{path}: invalid largebox quaternion")
        box_quat = torch.nn.functional.normalize(box_quat, dim=-1)
        self.object_pos_w = linear(object_state["pos"])
        self.object_quat_w = quat_slerp(box_quat[lo], box_quat[lo + 1], alpha)
        self.object_lin_vel_w = linear(object_state["lin_vel"])
        self.object_ang_vel_w = linear(object_state["ang_vel"])
        self.fps = np.array([50])
        self.num_frames = len(target_time)


class LargeboxReferenceCommand(MotionLibraryCommand):
    def __init__(self, cfg, env):
        # The reference already stores G1 link-origin twists from its MJCF.
        ReferenceTrajectoryCommand.__init__(self, cfg, env)
        self.reset_step = torch.full_like(self.frame_ids, -1)
        self.resample_counts = torch.zeros_like(self.frame_ids)
        self.box = env.scene["largebox"]

    def _load_reference(self, path):
        if self.cfg.additional_motions:
            raise ValueError("The G1 largebox environment expects one synchronized motion file")
        reference = LargeboxReference(
            path, self.tracked_body_ids, device=self.device,
            joint_names=self.robot.joint_names, body_names=self.robot.body_names,
        )
        self.motion_ends = torch.tensor([reference.num_frames], device=self.device)
        root = self.robot.body_names.index("pelvis")
        self.root_velocity = reference._body_linear_velocity_w[:, root]
        self.motion_contract = {"sha256": sha256(Path(path).read_bytes()).hexdigest()}
        self.motion_contracts = (self.motion_contract,)
        return reference

    def _resample_command(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(env_ids) == 0:
            return
        super()._resample_command(env_ids)
        frames = self.frame_ids[env_ids]
        ref = self.reference
        pos = ref.object_pos_w[frames] + self._env.scene.env_origins[env_ids]
        self.box.write_root_link_pose_to_sim_index(
            root_pose=torch.cat((pos, ref.object_quat_w[frames]), dim=-1), env_ids=env_ids,
        )
        self.box.write_root_link_velocity_to_sim_index(
            root_velocity=torch.cat((ref.object_lin_vel_w[frames], ref.object_ang_vel_w[frames]), dim=-1),
            env_ids=env_ids,
        )
