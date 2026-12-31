# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2Sim deployment contract for the ENGINEAI T800 Pro 25-DOF policy.

Pure Python (plus NumPy) so the contract can be unit-tested without MuJoCo or
PyTorch. All robot constants come from ``joint_spec.py``, the single source of
truth shared with the Isaac Lab training environment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..assets import joint_spec as spec


@dataclass(frozen=True)
class Sim2SimConfig:
    """Joint order, observation layout, PD gains and timing for MuJoCo."""

    joint_order: tuple[str, ...]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray
    velocity_limit: np.ndarray
    observation_dim: int = 87
    action_dim: int = 25
    sim_dt: float = 0.005
    control_dt: float = 0.02  # 50 Hz, matches sim.dt=0.005 * decimation=4
    initial_base_pos: tuple[float, float, float] = (0.0, 0.0, 1.02)
    initial_base_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    fall_height: float = 0.65
    action_clip: float = 1.0
    command_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (0.0, 1.5),  # vx (m/s), flat-env command range
        (-0.5, 0.5),  # vy (m/s)
        (-0.35, 0.35),  # wz (rad/s)
    )

    @property
    def substeps(self) -> int:
        ratio = self.control_dt / self.sim_dt
        if abs(ratio - round(ratio)) > 1e-9 or ratio < 1:
            raise ValueError(f"control_dt={self.control_dt} must be an integer multiple of sim_dt={self.sim_dt}")
        return int(round(ratio))

    def validate(self) -> None:
        n = self.action_dim
        if len(self.joint_order) != n:
            raise ValueError(f"expected {n} joint names, got {len(self.joint_order)}")
        for name, arr in (
            ("default_joint_pos", self.default_joint_pos),
            ("action_scale", self.action_scale),
            ("kp", self.kp),
            ("kd", self.kd),
            ("effort_limit", self.effort_limit),
            ("velocity_limit", self.velocity_limit),
        ):
            if arr.shape != (n,):
                raise ValueError(f"'{name}' has shape {arr.shape}, expected ({n},)")
        if self.observation_dim != 3 + 3 + 3 + 3 + 3 * n:
            raise ValueError("observation_dim must equal 12 + 3 * action_dim (87 for 25 DOF)")
        self.substeps
        if self.fall_height >= self.initial_base_pos[2]:
            raise ValueError("fall_height must be below initial base height")
        if any(lo > hi for lo, hi in self.command_limits):
            raise ValueError("invalid command_limits")


def _scale_for(joint_name: str) -> float:
    matches = [v for pat, v in spec.T800PRO_ACTION_SCALE.items() if re.fullmatch(pat, joint_name)]
    if len(matches) != 1:
        raise ValueError(f"action scale pattern for {joint_name} matched {len(matches)} rules")
    return matches[0]


def _actuator_params_for(joint_name: str) -> tuple[float, float, float, float]:
    """Return ``(kp, kd, effort_limit, velocity_limit)`` matching ``t800pro.py``."""
    e, v, g = spec.MOTOR_EFFORT_LIMITS, spec.MOTOR_VELOCITY_LIMITS, spec.ACTUATOR_GAINS

    if re.fullmatch(r".*_(HIP_PITCH|KNEE_PITCH)_.*", joint_name):
        kp, kd = g["hip_pitch" if "HIP_PITCH" in joint_name else "knee_pitch"]
        return kp, kd, e["Q300H_L"], v["Q300H_L"]
    if re.fullmatch(r".*_HIP_ROLL_.*", joint_name):
        return *g["hip_roll"], e["Q300H"], v["Q300H"]
    if re.fullmatch(r".*_HIP_YAW_.*", joint_name):
        return *g["hip_yaw"], e["Q200H"], v["Q200H"]
    if joint_name == "J12_TORSO_YAW":
        return *g["torso_yaw"], e["Q200H"], v["Q200H"]
    if re.fullmatch(r".*_ANKLE_.*", joint_name):
        return *g["ankle"], e["Q50H"], v["Q50H"]
    if re.fullmatch(r".*_SHOULDER_PITCH_.*", joint_name):
        return *g["shoulder_pitch"], e["Q50H"], v["Q50H"]
    if re.fullmatch(r".*_SHOULDER_ROLL_.*", joint_name):
        return *g["shoulder_roll"], e["Q50H"], v["Q50H"]
    if re.fullmatch(r".*_SHOULDER_YAW_.*", joint_name):
        return *g["shoulder_yaw"], e["Q50H"], v["Q50H"]
    if re.fullmatch(r".*_ELBOW_PITCH_.*", joint_name):
        return *g["elbow_pitch"], e["Q50H"], v["Q50H"]
    if re.fullmatch(r".*_ELBOW_YAW_.*", joint_name):
        return *g["elbow_yaw"], e["Q25H"], v["Q25H"]
    if joint_name in ("J41_HEAD_PITCH", "J42_HEAD_YAW"):
        return *g["head"], e["Q25H"], v["Q25H"]
    raise ValueError(f"no actuator parameters for joint {joint_name}")


def default_sim2sim_config() -> Sim2SimConfig:
    """Build the default 25-DOF Sim2Sim contract from ``joint_spec``."""
    joints = list(spec.T800PRO_25DOF_JOINT_NAMES)
    params = [_actuator_params_for(name) for name in joints]
    config = Sim2SimConfig(
        joint_order=tuple(joints),
        default_joint_pos=np.array([spec.T800PRO_DEFAULT_JOINT_POS[n] for n in joints], dtype=np.float64),
        action_scale=np.array([_scale_for(n) for n in joints], dtype=np.float64),
        kp=np.array([p[0] for p in params], dtype=np.float64),
        kd=np.array([p[1] for p in params], dtype=np.float64),
        effort_limit=np.array([p[2] for p in params], dtype=np.float64),
        velocity_limit=np.array([p[3] for p in params], dtype=np.float64),
    )
    config.validate()
    return config
