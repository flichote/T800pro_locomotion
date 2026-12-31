# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-terrain locomotion configuration for the ENGINEAI T800 Pro."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from t800pro_locomotion.assets import vram_profile as vram
from t800pro_locomotion.tasks.locomotion.velocity import mdp
from .rough_env_cfg import T800ProRoughEnvCfg


@configclass
class T800ProFlatEnvCfg(T800ProRoughEnvCfg):
    """Flat-ground velocity tracking with hardware-aligned command ranges."""

    def __post_init__(self):
        super().__post_init__()

        # Flat plane, no height scanner, no terrain curriculum.
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        self.curriculum.terrain_levels = None
        self.scene.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        )
        self.sim.physics_material = self.scene.terrain.physics_material

        # Collapse detection (LINK_BASE ~1.02 m when standing, 0.65 m only on fall).
        self.terminations.root_height_below_minimum = DoneTerm(
            func=mdp.root_height_below_minimum, params={"minimum_height": 0.65}
        )

        # Command ranges follow the official T800 Pro specs:
        # forward 0~1.5 m/s, reverse 0~0.8 m/s, lateral 0~0.5 m/s, yaw <= 20 deg/s.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.35, 0.35)

        # Reward shaping tuned for the 85.3 kg T800 Pro.
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 2.0
        self.rewards.lin_vel_z_l2.weight = -0.8
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.dof_acc_l2.weight = -1.0e-7
        self.rewards.dof_torques_l2.weight = -2.0e-6
        self.rewards.feet_air_time.weight = 0.8
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_HIP_.*", ".*_KNEE_.*", ".*_ANKLE_.*"]
        )
        self.events.push_robot = None


@configclass
class T800ProFlatEnvCfg_PLAY(T800ProFlatEnvCfg):
    """Evaluation configuration: deterministic forward walking."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = vram.NUM_ENVS_PLAY
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
