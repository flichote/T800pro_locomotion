# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resource profile tuned for an RTX 4090 Laptop GPU (16 GB VRAM).

Kept as a pure-Python module (no Isaac Sim / PyTorch dependency) so that
configuration self-checks and unit tests can validate it offline.

The main VRAM consumers in Isaac Lab locomotion training are:
1. Number of parallel environments (articulation state, contact sensors,
   observations, rewards, and PPO rollout storage all scale linearly).
2. PhysX GPU broad-phase / contact stream buffers (large pinned-host and
   GPU allocations by default).
3. Procedural terrain heightfield/trimesh resolution and sub-terrain count.
4. Height scanner ray count (every ray produces a per-env observation).
5. Policy/critic MLP width and rollout batch size.

All values below are deliberately conservative defaults for 16 GB. They can
be scaled up on 24 GB+ GPUs via ``--num_envs`` or by editing this profile.

Isaac Lab 3.1 exposes multiple physics backends. The default backend for this
project is ``isaacsim_physx`` (matching the official T800 Pro USD physics
properties); the ``newton_mjwarp`` preset is also provided for the Newton path.
Both sets of values are estimates, not 16 GB peak-VRAM measurements.
"""

from __future__ import annotations

# --- Parallel environments -------------------------------------------------
NUM_ENVS_TRAIN = 1024
NUM_ENVS_PLAY = 16

# --- Procedural rough terrain ----------------------------------------------
# Isaac Lab default is 10 x 20 = 200 sub-terrains (8 m x 8 m each).
# 6 x 8 = 48 keeps the full 6-level curriculum while cutting mesh memory ~76%.
TERRAIN_NUM_ROWS = 6
TERRAIN_NUM_COLS = 8
TERRAIN_MAX_INIT_TERRAIN_LEVEL = 5
TERRAIN_PLAY_NUM_ROWS = 3
TERRAIN_PLAY_NUM_COLS = 3

# --- Height scanner ---------------------------------------------------------
# 0.1 m resolution over [1.6, 1.0] m = 16 x 10 = 160 rays/env.
# 0.2 m resolution = 8 x 5 = 40 rays/env (4x less sensor + obs memory).
HEIGHT_SCANNER_RESOLUTION = 0.2
HEIGHT_SCANNER_SIZE = (1.6, 1.0)
HEIGHT_SCAN_DIMS = (8, 5)

# --- Fixed policy observation dimension (excluding height scan) ------------
BASE_POLICY_OBS_DIMS = 3 + 3 + 3 + 3 + 25 + 25 + 25  # = 87
POLICY_OBS_DIMS_FLAT = BASE_POLICY_OBS_DIMS
POLICY_OBS_DIMS_ROUGH = BASE_POLICY_OBS_DIMS + HEIGHT_SCAN_DIMS[0] * HEIGHT_SCAN_DIMS[1]  # = 127

# --- PhysX GPU buffers -----------------------------------------------------
# Isaac Lab 3.1 defaults (for 4096 envs / 24 GB+) are much larger:
#   gpu_max_rigid_contact_count            = 2**23
#   gpu_max_rigid_patch_count              = 5 * 2**15
#   gpu_found_lost_pairs_capacity          = 2**21
#   gpu_found_lost_aggregate_pairs_capacity = 2**25
#   gpu_total_aggregate_pairs_capacity     = 2**21
#   gpu_collision_stack_size               = 2**26
#   gpu_heap_capacity                      = 2**26
#   gpu_temp_buffer_capacity               = 2**24
# Sized here for 1024 x 25-DOF humanoids without buffer-overflow errors.
PHYSX_GPU_BUFFERS: dict[str, int] = {
    "gpu_max_rigid_contact_count": 2**20,
    "gpu_max_rigid_patch_count": 2**15,
    "gpu_found_lost_pairs_capacity": 2**19,
    "gpu_found_lost_aggregate_pairs_capacity": 2**21,
    "gpu_total_aggregate_pairs_capacity": 2**19,
    "gpu_collision_stack_size": 2**22,
    "gpu_heap_capacity": 2**24,
    "gpu_temp_buffer_capacity": 2**22,
}
# Pair/contact-count buffers (unit: entries) vs. byte-size buffers (unit: bytes)
# have different units; check them against separate budgets.
PHYSX_GPU_PAIR_BUFFERS = (
    "gpu_max_rigid_contact_count",
    "gpu_max_rigid_patch_count",
    "gpu_found_lost_pairs_capacity",
    "gpu_found_lost_aggregate_pairs_capacity",
    "gpu_total_aggregate_pairs_capacity",
)

# --- Newton MJWarp buffers (alternative backend, `physics=newton_mjwarp`) --
# Isaac Lab 3.1 core.velocity RoughPhysicsCfg defaults:
# njmax=1000, nconmax=300, max_triangle_pairs=2_500_000, num_substeps=2.
# Conservative 16 GB estimates for 1024 x 25-DOF humanoids, untested.
NEWTON_MJWARP_NJMAX = 200
NEWTON_MJWARP_NCONMAX = 100
NEWTON_MJWARP_MAX_TRIANGLE_PAIRS = 1_000_000
NEWTON_MJWARP_NUM_SUBSTEPS = 2

# --- RSL-RL PPO network / rollout ------------------------------------------
ACTOR_HIDDEN_DIMS = [256, 128, 64]
CRITIC_HIDDEN_DIMS = [256, 128, 64]
NUM_STEPS_PER_ENV = 24
NUM_MINI_BATCHES = 4
