# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline tests for the MuJoCo Sim2Sim contract and URDF->MJCF converter."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "source" / "t800pro_locomotion"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from t800pro_locomotion.assets import joint_spec as spec  # noqa: E402
from t800pro_locomotion.deploy import default_sim2sim_config  # noqa: E402
from urdf_to_mjcf import _rpy_to_quat_wxyz, urdf_to_mjcf  # noqa: E402


def test_sim2sim_config_matches_training_contract():
    cfg = default_sim2sim_config()
    assert cfg.joint_order == spec.T800PRO_25DOF_JOINT_NAMES
    assert cfg.action_dim == 25
    assert cfg.observation_dim == 87
    assert cfg.substeps == 4
    assert abs(cfg.control_dt - 0.02) < 1e-9  # 50 Hz
    for arr in (cfg.default_joint_pos, cfg.action_scale, cfg.kp, cfg.kd, cfg.effort_limit, cfg.velocity_limit):
        assert arr.shape == (25,)
    assert (cfg.kp > 0).all() and (cfg.kd > 0).all()
    assert (cfg.effort_limit > 0).all() and (cfg.velocity_limit > 0).all()
    assert cfg.fall_height < cfg.initial_base_pos[2]
    cfg.validate()


def test_action_scale_matches_training_regex_rules():
    import re

    cfg = default_sim2sim_config()
    for name, value in zip(cfg.joint_order, cfg.action_scale):
        matches = [v for pat, v in spec.T800PRO_ACTION_SCALE.items() if re.fullmatch(pat, name)]
        assert len(matches) == 1
        assert value == pytest.approx(matches[0])


def test_rpy_to_quat_identity_and_90deg_yaw():
    assert _rpy_to_quat_wxyz(0.0, 0.0, 0.0) == pytest.approx((1.0, 0.0, 0.0, 0.0))
    w, x, y, z = _rpy_to_quat_wxyz(0.0, 0.0, 3.141592653589793)
    assert w == pytest.approx(0.0, abs=1e-7)
    assert z == pytest.approx(1.0, abs=1e-7)


def test_urdf_to_mjcf_minimal(tmp_path: Path):
    urdf = tmp_path / "mini.urdf"
    urdf.write_text(
        """<robot name="mini">
  <link name="base">
    <inertial><origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/><inertia ixx="1" ixy="0" ixz="0" iyy="2" iyz="0" izz="3"/></inertial>
    <collision><origin xyz="0 0 0" rpy="0 0 0"/><geometry><box size="0.2 0.4 0.6"/></geometry></collision>
  </link>
  <link name="child">
    <inertial><origin xyz="0 0 -0.1" rpy="0 0 0"/>
      <mass value="0.5"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.2" iyz="0" izz="0.3"/></inertial>
  </link>
  <joint name="J0" type="revolute">
    <parent link="base"/><child link="child"/>
    <origin xyz="0 0 -0.5" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="50" velocity="10"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    xml, stats = urdf_to_mjcf(urdf, ("J0",))
    root = ET.fromstring(xml)
    assert stats["hinge_joints"] == 1
    assert stats["geoms"] == 1
    assert root.find(".//inertial").attrib["fullinertia"] == "1 2 3 0 0 0"
    assert root.find(".//geom[@name='col_base_0']").attrib["size"] == "0.1 0.2 0.3"
    assert root.find(".//actuator/motor").attrib["joint"] == "J0"
    assert root.find(".//body/freejoint") is not None


@pytest.mark.skipif(not spec.URDF_25DOF_PATH.is_file(), reason="official URDF not fetched yet")
def test_urdf_to_mjcf_official_joint_order():
    xml, stats = urdf_to_mjcf(spec.URDF_25DOF_PATH, spec.T800PRO_25DOF_JOINT_NAMES)
    root = ET.fromstring(xml)
    hinges = [j.attrib["name"] for j in root.findall(".//body/joint") if j.attrib.get("type") == "hinge"]
    motors = [a.attrib["joint"] for a in root.findall(".//actuator/motor")]
    assert hinges == list(spec.T800PRO_25DOF_JOINT_NAMES)
    assert motors == list(spec.T800PRO_25DOF_JOINT_NAMES)
    assert stats["skipped_dae"] == 2
