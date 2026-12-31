# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Register T800 Pro velocity locomotion Gym environments (Isaac Lab 3.1)."""

import gymnasium as gym

_PACKAGE = "t800pro_locomotion.tasks.locomotion.velocity.config.t800pro"
_AGENTS = f"{_PACKAGE}.agents.rsl_rl_ppo_cfg"

gym.register(
    id="Isaac-Velocity-Flat-T800Pro",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.flat_env_cfg:T800ProFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:T800ProFlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-T800Pro-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.flat_env_cfg:T800ProFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:T800ProFlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-T800Pro",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.rough_env_cfg:T800ProRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:T800ProRoughPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-T800Pro-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.rough_env_cfg:T800ProRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{_AGENTS}:T800ProRoughPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
