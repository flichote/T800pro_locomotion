# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab articulation configurations for the ENGINEAI T800 Pro humanoid.

The USD assets are fetched from the official model repository by
``scripts/fetch_assets.py``. See README.md for details.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

from . import joint_spec as spec


def require_assets(variant: str = "25dof") -> str:
    """Return the USD path for ``variant`` or raise an actionable error."""
    usd_path = spec.USD_25DOF_PATH if variant == "25dof" else spec.USD_43DOF_PATH
    if not usd_path.is_file():
        raise FileNotFoundError(
            f"T800 Pro USD asset not found: {usd_path}\n"
            "Run: python scripts/fetch_assets.py --variant " + variant
        )
    return str(usd_path)


def _build_actuators(include_hands: bool = False) -> dict[str, ImplicitActuatorCfg]:
    e = spec.MOTOR_EFFORT_LIMITS
    v = spec.MOTOR_VELOCITY_LIMITS
    a = spec.MOTOR_ARMATURE
    g = spec.ACTUATOR_GAINS

    actuators: dict[str, ImplicitActuatorCfg] = {
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_HIP_.*", ".*_KNEE_.*"],
            joint_effort_limit={
                ".*_HIP_PITCH_.*": e["Q300H_L"],
                ".*_KNEE_PITCH_.*": e["Q300H_L"],
                ".*_HIP_ROLL_.*": e["Q300H"],
                ".*_HIP_YAW_.*": e["Q200H"],
            },
            joint_velocity_limit={
                ".*_HIP_PITCH_.*": v["Q300H_L"],
                ".*_KNEE_PITCH_.*": v["Q300H_L"],
                ".*_HIP_ROLL_.*": v["Q300H"],
                ".*_HIP_YAW_.*": v["Q200H"],
            },
            stiffness={
                ".*_HIP_PITCH_.*": g["hip_pitch"][0],
                ".*_KNEE_PITCH_.*": g["knee_pitch"][0],
                ".*_HIP_ROLL_.*": g["hip_roll"][0],
                ".*_HIP_YAW_.*": g["hip_yaw"][0],
            },
            damping={
                ".*_HIP_PITCH_.*": g["hip_pitch"][1],
                ".*_KNEE_PITCH_.*": g["knee_pitch"][1],
                ".*_HIP_ROLL_.*": g["hip_roll"][1],
                ".*_HIP_YAW_.*": g["hip_yaw"][1],
            },
            armature={
                ".*_HIP_PITCH_.*": a["Q300H_L"],
                ".*_KNEE_PITCH_.*": a["Q300H_L"],
                ".*_HIP_ROLL_.*": a["Q300H"],
                ".*_HIP_YAW_.*": a["Q200H"],
            },
            friction={
                ".*_HIP_PITCH_.*": 0.10,
                ".*_KNEE_PITCH_.*": 0.10,
                ".*_HIP_ROLL_.*": 0.10,
                ".*_HIP_YAW_.*": 0.05,
            },
            dynamic_friction={
                ".*_HIP_PITCH_.*": 0.08,
                ".*_KNEE_PITCH_.*": 0.08,
                ".*_HIP_ROLL_.*": 0.08,
                ".*_HIP_YAW_.*": 0.04,
            },
            viscous_friction={
                ".*_HIP_PITCH_.*": 0.010,
                ".*_KNEE_PITCH_.*": 0.010,
                ".*_HIP_ROLL_.*": 0.010,
                ".*_HIP_YAW_.*": 0.005,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ANKLE_.*"],
            joint_effort_limit=e["Q50H"],
            joint_velocity_limit=v["Q50H"],
            stiffness=g["ankle"][0],
            damping=g["ankle"][1],
            armature=a["Q50H"],
            friction={"J04_ANKLE_PITCH_.*|J10_ANKLE_PITCH_.*": 0.15, ".*_ANKLE_ROLL_.*": 0.12},
            dynamic_friction={"J04_ANKLE_PITCH_.*|J10_ANKLE_PITCH_.*": 0.12, ".*_ANKLE_ROLL_.*": 0.10},
            viscous_friction={"J04_ANKLE_PITCH_.*|J10_ANKLE_PITCH_.*": 0.015, ".*_ANKLE_ROLL_.*": 0.012},
        ),
        "torso": ImplicitActuatorCfg(
            joint_names_expr=["J12_TORSO_YAW"],
            joint_effort_limit=e["Q200H"],
            joint_velocity_limit=v["Q200H"],
            stiffness=g["torso_yaw"][0],
            damping=g["torso_yaw"][1],
            armature=a["Q200H"],
            friction=0.08,
            dynamic_friction=0.06,
            viscous_friction=0.008,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[".*_SHOULDER_.*", ".*_ELBOW_.*"],
            joint_effort_limit={
                ".*_ELBOW_YAW_.*": e["Q25H"],
                ".*": e["Q50H"],
            },
            joint_velocity_limit={
                ".*_ELBOW_YAW_.*": v["Q25H"],
                ".*": v["Q50H"],
            },
            stiffness={
                ".*_SHOULDER_PITCH_.*": g["shoulder_pitch"][0],
                ".*_SHOULDER_ROLL_.*": g["shoulder_roll"][0],
                ".*_SHOULDER_YAW_.*": g["shoulder_yaw"][0],
                ".*_ELBOW_PITCH_.*": g["elbow_pitch"][0],
                ".*_ELBOW_YAW_.*": g["elbow_yaw"][0],
            },
            damping={
                ".*_SHOULDER_PITCH_.*": g["shoulder_pitch"][1],
                ".*_SHOULDER_ROLL_.*": g["shoulder_roll"][1],
                ".*_SHOULDER_YAW_.*": g["shoulder_yaw"][1],
                ".*_ELBOW_PITCH_.*": g["elbow_pitch"][1],
                ".*_ELBOW_YAW_.*": g["elbow_yaw"][1],
            },
            armature={
                ".*_ELBOW_YAW_.*": a["Q25H"],
                ".*": a["Q50H"],
            },
            friction=0.10,
            dynamic_friction=0.08,
            viscous_friction=0.010,
        ),
        "head": ImplicitActuatorCfg(
            joint_names_expr=["J41_HEAD_PITCH", "J42_HEAD_YAW"],
            joint_effort_limit=e["Q25H"],
            joint_velocity_limit=v["Q25H"],
            stiffness=g["head"][0],
            damping=g["head"][1],
            armature=a["Q25H"],
            friction=0.05,
            dynamic_friction=0.04,
            viscous_friction=0.005,
        ),
    }

    if include_hands:
        # Hands are locked near the neutral pose during locomotion; low gains
        # keep them compliant without adding unstable high-frequency dynamics.
        actuators["hands"] = ImplicitActuatorCfg(
            joint_names_expr=[".*WRIST_.*", ".*THUMB_.*", ".*INDEX_.*", ".*MIDDLE_.*"],
            joint_effort_limit=e["Q25H"],
            joint_velocity_limit=v["Q25H"],
            stiffness=g["hand"][0],
            damping=g["hand"][1],
            armature=a["Q25H"],
            friction=0.05,
            dynamic_friction=0.04,
            viscous_friction=0.005,
        )

    return actuators


@configclass
class T800ProArticulationCfg(ArticulationCfg):
    """Articulation config with a stable USD path resolved at import time."""

    active_joint_names: list[str] | None = None


def _make_cfg(variant: str) -> T800ProArticulationCfg:
    include_hands = variant == "43dof"
    usd_path = spec.USD_25DOF_PATH if not include_hands else spec.USD_43DOF_PATH
    active_joints = list(spec.T800PRO_25DOF_JOINT_NAMES)
    return T800ProArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.abspath(str(usd_path)),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # Zero-pose foot offset is ~0.949 m below LINK_BASE; 1.02 m lets
            # the slightly bent standing pose settle onto the ground.
            pos=(0.0, 0.0, 1.02),
            joint_pos=dict(spec.T800PRO_DEFAULT_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators=_build_actuators(include_hands=include_hands),
        active_joint_names=active_joints,
    )


T800PRO_25DOF_CFG = _make_cfg("25dof")
"""Official T800 Pro 25-DOF USD (wrist/fingers fixed). Recommended for locomotion."""

T800PRO_43DOF_CFG = _make_cfg("43dof")
"""Full T800 Pro 43-DOF model; requires USD conversion from the official URDF."""
