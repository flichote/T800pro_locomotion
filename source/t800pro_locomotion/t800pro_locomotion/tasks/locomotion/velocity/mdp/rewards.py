# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom reward terms for the ENGINEAI T800 Pro locomotion task."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from t800pro_locomotion.assets.joint_spec import T800PRO_MIRROR_PAIRS


def symmetry_joint_deviation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    mirror_pairs: Sequence[tuple[str, str, int]] = T800PRO_MIRROR_PAIRS,
) -> torch.Tensor:
    """Penalize left/right joint asymmetry of the humanoid.

    For each ``(left_joint, right_joint, sign)`` triple, the residual is
    ``q_left - sign * q_right``. ``sign`` is ``-1`` for joints whose rotation
    axis is mirrored across the sagittal plane (roll/yaw) and ``+1`` for
    pitch joints. Equal gait amplitude on both sides yields a zero penalty.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos
    name_to_idx = {name: idx for idx, name in enumerate(asset.joint_names)}

    penalty = torch.zeros(env.num_envs, device=joint_pos.device, dtype=joint_pos.dtype)
    for left, right, sign in mirror_pairs:
        li = name_to_idx.get(left)
        ri = name_to_idx.get(right)
        if li is None or ri is None:
            continue
        residual = joint_pos[:, li] - sign * joint_pos[:, ri]
        penalty = penalty + residual.square()
    return penalty
