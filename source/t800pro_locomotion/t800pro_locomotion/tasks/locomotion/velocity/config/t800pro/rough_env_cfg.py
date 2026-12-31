# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Rough-terrain locomotion configuration for the ENGINEAI T800 Pro."""

from __future__ import annotations

from isaaclab.utils import configclass, replace

from t800pro_locomotion.assets import vram_profile as vram
from t800pro_locomotion.assets.t800pro import T800PRO_25DOF_CFG
from t800pro_locomotion.tasks.locomotion.velocity.velocity_env_cfg import T800ProVelocityRoughEnvCfg


@configclass
class T800ProRoughEnvCfg(T800ProVelocityRoughEnvCfg):
    """Train velocity tracking over procedurally generated rough terrain."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = replace(T800PRO_25DOF_CFG, prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class T800ProRoughEnvCfg_PLAY(T800ProRoughEnvCfg):
    """Evaluation configuration: deterministic, single forward-speed command."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = vram.NUM_ENVS_PLAY
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = vram.TERRAIN_PLAY_NUM_ROWS
            self.scene.terrain.terrain_generator.num_cols = vram.TERRAIN_PLAY_NUM_COLS
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.commands.base_velocity.ranges.lin_vel_x = (0.8, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
