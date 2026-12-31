# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configurations for T800 Pro velocity locomotion (Isaac Lab 3.1)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from t800pro_locomotion.assets import vram_profile as vram


@configclass
class T800ProRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = vram.NUM_STEPS_PER_ENV
    max_iterations = 5000
    save_interval = 100
    experiment_name = "t800pro_rough"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=list(vram.ACTOR_HIDDEN_DIMS),
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=list(vram.CRITIC_HIDDEN_DIMS),
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=vram.NUM_MINI_BATCHES,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class T800ProFlatPPORunnerCfg(T800ProRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 3000
        self.experiment_name = "t800pro_flat"
