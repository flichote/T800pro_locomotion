# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Structure adapted from NVIDIA Isaac Lab v3.1.0's
# ``isaaclab_tasks/core/velocity/velocity_env_cfg.py`` (BSD-3-Clause).

"""Base velocity-tracking locomotion environment for the ENGINEAI T800 Pro."""

from __future__ import annotations

import math
from dataclasses import MISSING

from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
)

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip
from isaaclab_tasks.utils import PresetCfg

from t800pro_locomotion.assets import vram_profile as vram
from t800pro_locomotion.assets.joint_spec import (
    T800PRO_ACTION_SCALE,
    T800PRO_25DOF_JOINT_NAMES,
    T800PRO_BASE_BODY,
    T800PRO_UNDESIRED_CONTACT_BODIES,
)
from t800pro_locomotion.tasks.locomotion.velocity import mdp

# Joint observation/action ordering is fixed to the official URDF order.
JOINT_ENTITY_CFG = SceneEntityCfg(
    "robot", joint_names=list(T800PRO_25DOF_JOINT_NAMES), preserve_order=True
)
UNDESIRED_CONTACT_NAMES = list(T800PRO_UNDESIRED_CONTACT_BODIES)
FOOT_CONTACT_NAMES = ["LINK_FOOT_.*"]


@configclass
class T800ProPhysicsCfg(PresetCfg):
    """Isaac Lab 3.1 physics backend presets, sized for 16 GB VRAM.

    ``isaacsim_physx`` is the default because the official T800 Pro USD authors
    PhysX collision/material properties. ``newton_mjwarp`` is exposed for the
    Newton backend (``physics=newton_mjwarp``) and is not yet validated on this
    robot. Both presets receive the 16 GB conservative buffers in
    ``T800ProVelocityRoughEnvCfg.__post_init__``.
    """

    isaacsim_physx = PhysxCfg()
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=vram.NEWTON_MJWARP_NJMAX,
            nconmax=vram.NEWTON_MJWARP_NCONMAX,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(
            max_triangle_pairs=vram.NEWTON_MJWARP_MAX_TRIANGLE_PAIRS
        ),
        num_substeps=vram.NEWTON_MJWARP_NUM_SUBSTEPS,
        debug_mode=False,
    )
    default = isaacsim_physx


@configclass
class T800ProSceneCfg(InteractiveSceneCfg):
    """Scene with rough terrains, a T800 Pro articulation and contact sensors."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=replace(
            ROUGH_TERRAINS_CFG,
            num_rows=vram.TERRAIN_NUM_ROWS,
            num_cols=vram.TERRAIN_NUM_COLS,
        ),
        max_init_terrain_level=vram.TERRAIN_MAX_INIT_TERRAIN_LEVEL,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=(
                f"{ISAACLAB_NUCLEUS_DIR}/Materials/"
                "TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl"
            ),
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = MISSING

    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + T800PRO_BASE_BODY,
        update_period=0.02,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(
            resolution=vram.HEIGHT_SCANNER_RESOLUTION,
            size=list(vram.HEIGHT_SCANNER_SIZE),
        ),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        update_period=0.005,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAACLAB_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """Velocity command ranges bounded by the T800 Pro hardware envelope."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.05,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            # Hardware: forward <= 1.5 m/s, reverse <= 0.8 m/s, lateral <= 0.5 m/s,
            # yaw <= 20 deg/s (0.35 rad/s). Training stays within these limits.
            lin_vel_x=(-0.6, 1.2),
            lin_vel_y=(-0.4, 0.4),
            ang_vel_z=(-0.35, 0.35),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class ActionsCfg:
    """Joint position targets: 25 dims, matching ``T800PRO_25DOF_JOINT_NAMES``."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(T800PRO_25DOF_JOINT_NAMES),
        scale=dict(T800PRO_ACTION_SCALE),
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Policy (noisy) and critic (clean) observation groups."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": JOINT_ENTITY_CFG}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": JOINT_ENTITY_CFG}, noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": JOINT_ENTITY_CFG})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": JOINT_ENTITY_CFG})
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Domain randomization and reset events."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.7, 1.1),
            "dynamic_friction_range": (0.5, 0.9),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=T800PRO_BASE_BODY),
            "mass_distribution_params": (-3.0, 5.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=T800PRO_BASE_BODY),
            "com_range": {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.02, 0.02)},
        },
    )

    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=T800PRO_BASE_BODY),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    # Humanoids must start close to their standing pose to avoid immediate falls.
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )


@configclass
class RewardsCfg:
    """Velocity tracking, gait quality and regularization rewards."""

    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    # -- task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # -- penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.8)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_HIP_.*", ".*_KNEE_.*", ".*_ANKLE_.*"])},
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.25e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_HIP_.*", ".*_KNEE_.*"])},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)

    # -- gait
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_CONTACT_NAMES),
            "threshold": 0.35,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_CONTACT_NAMES),
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_CONTACT_NAMES),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UNDESIRED_CONTACT_NAMES),
            "threshold": 1.0,
        },
    )

    # -- joint regularization
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ANKLE_.*"])},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_HIP_YAW_.*", ".*_HIP_ROLL_.*"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_SHOULDER_.*", ".*_ELBOW_.*"])},
    )
    joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["J12_TORSO_YAW"])},
    )
    symmetry_joint_deviation = RewTerm(func=mdp.symmetry_joint_deviation_l2, weight=-0.05)


@configclass
class TerminationsCfg:
    """Episode termination conditions."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UNDESIRED_CONTACT_NAMES),
            "threshold": 1.0,
        },
    )


@configclass
class CurriculumCfg:
    """Terrain difficulty curriculum for rough-terrain training."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class T800ProVelocityRoughEnvCfg(ManagerBasedRLEnvCfg):
    """Base rough-terrain velocity locomotion environment for the T800 Pro."""

    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4, physics=T800ProPhysicsCfg())
    scene: T800ProSceneCfg = T800ProSceneCfg(num_envs=vram.NUM_ENVS_TRAIN, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4  # 50 Hz policy (dt = 0.005 * 4 = 0.02 s)
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        # Cap PhysX GPU/pinned-host buffers for 16 GB VRAM (see vram_profile).
        for field, value in vram.PHYSX_GPU_BUFFERS.items():
            setattr(self.sim.physics.isaacsim_physx, field, value)

        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False
