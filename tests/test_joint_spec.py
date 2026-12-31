# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests that run without Isaac Sim / Isaac Lab installed."""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "source" / "t800pro_locomotion"))

from t800pro_locomotion.assets import joint_spec as spec  # noqa: E402
from t800pro_locomotion.assets import vram_profile as vram  # noqa: E402


def test_joint_counts_and_uniqueness():
    assert len(spec.T800PRO_25DOF_JOINT_NAMES) == 25
    assert len(spec.T800PRO_43DOF_JOINT_NAMES) == 43
    assert len(set(spec.T800PRO_25DOF_JOINT_NAMES)) == 25
    assert len(set(spec.T800PRO_43DOF_JOINT_NAMES)) == 43
    assert set(spec.T800PRO_25DOF_JOINT_NAMES).issubset(spec.T800PRO_43DOF_JOINT_NAMES)


@pytest.mark.parametrize("joint_name", spec.T800PRO_25DOF_JOINT_NAMES)
def test_action_scale_covers_each_joint_once(joint_name):
    matches = [p for p in spec.T800PRO_ACTION_SCALE if re.fullmatch(p, joint_name)]
    assert len(matches) == 1
    assert 0.0 < spec.T800PRO_ACTION_SCALE[matches[0]] <= 1.0


def test_mirror_pairs_and_default_pose():
    used = set()
    for left, right, sign in spec.T800PRO_MIRROR_PAIRS:
        assert sign in (-1, 1)
        assert left in spec.T800PRO_25DOF_JOINT_NAMES
        assert right in spec.T800PRO_25DOF_JOINT_NAMES
        assert left not in used and right not in used
        used.update((left, right))
        q_l = spec.T800PRO_DEFAULT_JOINT_POS[left]
        q_r = spec.T800PRO_DEFAULT_JOINT_POS[right]
        assert q_l == pytest.approx(sign * q_r)


def test_default_pose_covers_all_joints():
    assert set(spec.T800PRO_43DOF_JOINT_NAMES).issubset(spec.T800PRO_DEFAULT_JOINT_POS)


def test_vram_profile_fits_16gb_budget():
    assert 512 <= vram.NUM_ENVS_TRAIN <= 2048
    assert vram.NUM_ENVS_PLAY <= 32
    assert vram.TERRAIN_MAX_INIT_TERRAIN_LEVEL < vram.TERRAIN_NUM_ROWS
    assert vram.TERRAIN_NUM_ROWS * vram.TERRAIN_NUM_COLS <= 64
    assert vram.TERRAIN_PLAY_NUM_ROWS * vram.TERRAIN_PLAY_NUM_COLS <= 9
    assert vram.HEIGHT_SCAN_DIMS[0] * vram.HEIGHT_SCAN_DIMS[1] <= 64
    assert vram.POLICY_OBS_DIMS_FLAT == 87
    assert vram.POLICY_OBS_DIMS_ROUGH == 87 + vram.HEIGHT_SCAN_DIMS[0] * vram.HEIGHT_SCAN_DIMS[1]
    assert all(vram.PHYSX_GPU_BUFFERS[key] <= 2**21 for key in vram.PHYSX_GPU_PAIR_BUFFERS)
    assert all(value <= 2**24 for value in vram.PHYSX_GPU_BUFFERS.values())
    assert vram.NEWTON_MJWARP_NJMAX <= 400
    assert vram.NEWTON_MJWARP_NCONMAX <= 200
    assert vram.NEWTON_MJWARP_MAX_TRIANGLE_PAIRS <= 2_500_000
    assert max(vram.ACTOR_HIDDEN_DIMS) <= 256
    assert max(vram.CRITIC_HIDDEN_DIMS) <= 256


@pytest.mark.skipif(not spec.URDF_25DOF_PATH.is_file(), reason="official URDF not fetched yet")
def test_official_25dof_urdf_matches_spec():
    root = ET.parse(spec.URDF_25DOF_PATH).getroot()
    actual = [j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") == "revolute"]
    assert actual == list(spec.T800PRO_25DOF_JOINT_NAMES)
