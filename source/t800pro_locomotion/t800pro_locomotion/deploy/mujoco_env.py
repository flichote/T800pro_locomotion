# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MuJoCo Sim2Sim environment matching the Isaac Lab observation/action contract.

Observation layout (87 dims for 25 DOF, identical to ``ObservationsCfg.PolicyCfg``
with ``enable_corruption=False``)::

    base_lin_vel(3) | base_ang_vel(3) | projected_gravity(3) |
    velocity_commands(3) | joint_pos_rel(25) | joint_vel_rel(25) | last_action(25)

Action layout (25 dims): clipped network output scaled by ``action_scale`` and
added to ``default_joint_pos`` (matching ``JointPositionActionCfg`` with
``use_default_offset=True``). PD torques are clipped per joint to the official
URDF effort limits.

Note: MuJoCo and Isaac Lab (PhysX) differ in contact models, friction and
solvers. Passing this check only shows the exported policy survives an
independent physics engine; it is not proof of real-robot safety.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Sim2SimConfig, default_sim2sim_config


class T800ProMujocoEnv:
    """Floating-base T800 Pro 25-DOF MuJoCo plant with a 50 Hz policy loop."""

    def __init__(
        self,
        mjcf_path: Path | str,
        config: Sim2SimConfig | None = None,
        command: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ):
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover - optional runtime dependency
            raise ImportError(
                "MuJoCo >= 4.0 is required. Install it in a separate Sim2Sim environment with: "
                "python -m pip install 'mujoco>=4.0'"
            ) from exc

        self._mujoco = mujoco
        self.config = config or default_sim2sim_config()
        self.config.validate()
        self.mjcf_path = Path(mjcf_path)
        if not self.mjcf_path.is_file():
            raise FileNotFoundError(f"MJCF not found: {self.mjcf_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.model.opt.timestep = self.config.sim_dt
        self.data = mujoco.MjData(self.model)

        free_joints = [
            int(jid)
            for jid in range(self.model.njnt)
            if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
        ]
        if len(free_joints) != 1:
            raise RuntimeError(f"expected exactly one free joint, found {len(free_joints)}")
        self._free_joint_id = free_joints[0]
        self._root_qpos_adr = int(self.model.jnt_qposadr[self._free_joint_id])
        self._root_body_id = int(self.model.jnt_bodyid[self._free_joint_id])

        joint_ids: list[int] = []
        actuator_ids: list[int] = []
        for name in self.config.joint_order:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{name}")
            if jid < 0 or aid < 0:
                raise RuntimeError(f"joint '{name}' or actuator 'motor_{name}' missing in {self.mjcf_path}")
            joint_ids.append(jid)
            actuator_ids.append(aid)

        self._joint_qpos_adr = np.asarray([self.model.jnt_qposadr[j] for j in joint_ids], dtype=np.int32)
        self._joint_dof_adr = np.asarray([self.model.jnt_dofadr[j] for j in joint_ids], dtype=np.int32)
        self._actuator_ids = np.asarray(actuator_ids, dtype=np.int32)
        self._last_action = np.zeros(self.config.action_dim, dtype=np.float64)
        self._max_torque = 0.0
        self.set_command(command)
        self.reset()

    def set_command(self, command: tuple[float, float, float] | np.ndarray) -> None:
        cmd = np.asarray(command, dtype=np.float64).reshape(3)
        limits = np.asarray(self.config.command_limits, dtype=np.float64)
        if np.any(cmd < limits[:, 0]) or np.any(cmd > limits[:, 1]):
            raise ValueError(f"command {cmd.tolist()} outside limits {limits.tolist()}")
        self.command = cmd

    def reset(self) -> None:
        self._mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._root_qpos_adr : self._root_qpos_adr + 3] = self.config.initial_base_pos
        self.data.qpos[self._root_qpos_adr + 3 : self._root_qpos_adr + 7] = self.config.initial_base_quat_wxyz
        self.data.qpos[self._joint_qpos_adr] = self.config.default_joint_pos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self._last_action[:] = 0.0
        self._max_torque = 0.0
        self._mujoco.mj_forward(self.model, self.data)

    def observation(self) -> np.ndarray:
        """Return the 87-dimensional clean policy observation."""
        cvel = self.data.cvel[self._root_body_id]
        rot = self.data.xmat[self._root_body_id].reshape(3, 3)
        projected_gravity = -rot[2, :]  # world gravity (0,0,-1) rotated into body frame
        joint_pos = self.data.qpos[self._joint_qpos_adr]
        joint_vel = self.data.qvel[self._joint_dof_adr]
        return np.concatenate(
            (
                cvel[:3],
                cvel[3:],
                projected_gravity,
                self.command,
                joint_pos - self.config.default_joint_pos,
                joint_vel,
                self._last_action,
            )
        ).astype(np.float32)

    def step(self, action: np.ndarray) -> bool:
        """Apply one 50 Hz policy step; return True if the robot has fallen."""
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(self.config.action_dim),
                         -self.config.action_clip, self.config.action_clip)
        target = self.config.default_joint_pos + self.config.action_scale * action

        for _ in range(self.config.substeps):
            pos = self.data.qpos[self._joint_qpos_adr]
            vel = self.data.qvel[self._joint_dof_adr]
            torque = np.clip(
                self.config.kp * (target - pos) - self.config.kd * vel,
                -self.config.effort_limit,
                self.config.effort_limit,
            )
            self._max_torque = max(self._max_torque, float(np.max(np.abs(torque))))
            self.data.ctrl[:] = 0.0
            self.data.ctrl[self._actuator_ids] = torque
            self._mujoco.mj_step(self.model, self.data)

        self._last_action = action
        return self.base_height < self.config.fall_height

    @property
    def base_height(self) -> float:
        return float(self.data.qpos[self._root_qpos_adr + 2])

    @property
    def base_linear_velocity_body(self) -> np.ndarray:
        return self.data.cvel[self._root_body_id, :3].copy()

    @property
    def base_angular_velocity_body(self) -> np.ndarray:
        return self.data.cvel[self._root_body_id, 3:].copy()

    @property
    def max_torque(self) -> float:
        return self._max_torque
