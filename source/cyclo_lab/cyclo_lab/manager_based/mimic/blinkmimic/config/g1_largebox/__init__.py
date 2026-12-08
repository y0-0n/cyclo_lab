# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Register the G1 largebox reference environment."""

import gymnasium as gym

gym.register(
    id="Cyclo-BlinkMimic-G1-LargeBox-001",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.task_001:G1LargeboxEnvCfg",
        "learner_cfg_entry_point": "cyclo_lab.manager_based.mimic.blinkmimic.training.runner:BlinkCfg",
    },
)
