# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Register the flat-terrain velocity task for the local G1 MJCF."""

import gymnasium as gym

gym.register(
    id="Cyclo-Velocity-Flat-G1-29DoF-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G129DoFFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:G129DoFFlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
