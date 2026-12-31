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


@pytest.mark.skipif(not spec.URDF_25DOF_PATH.is_file(), reason="official URDF not fetched yet")
def test_official_25dof_urdf_matches_spec():
    root = ET.parse(spec.URDF_25DOF_PATH).getroot()
    actual = [j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") == "revolute"]
    assert actual == list(spec.T800PRO_25DOF_JOINT_NAMES)
