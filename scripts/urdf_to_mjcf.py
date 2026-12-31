#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert the official T800 Pro 25-DOF URDF into a MuJoCo MJCF for Sim2Sim.

The ENGINEAI model description repository ships URDF and USD assets but no
MJCF. This converter builds a *physics-equivalent* MJCF from the official URDF:

* link masses, inertias and inertial offsets;
* joint hierarchy, origins, axes, limits and effort limits;
* primitive collision geometries (sphere / box / cylinder).

Known limitations (documented in README):

* The official URDF references COLLADA ``.dae`` meshes, which MuJoCo cannot
  load; visual meshes and the two ``.dae`` collision meshes on the ankle-roll
  links are skipped. Collision is represented by the URDF's primitive shapes.
* Motor friction / viscous friction / rotor armature configured in Isaac Lab
  are not encoded in URDF, so the MuJoCo model uses ideal PD actuators and
  must be cross-checked against Isaac Lab before trusting Sim2Sim results.

The script depends only on the Python standard library.
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "source" / "t800pro_locomotion"))

from t800pro_locomotion.assets.joint_spec import (  # noqa: E402
    T800PRO_25DOF_JOINT_NAMES,
    URDF_25DOF_PATH,
)

DEFAULT_MJCF_PATH = URDF_25DOF_PATH.parents[1] / "mjcf" / "t800pro_25dof.xml"


def _vec(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not text:
        return default
    parts = tuple(float(x) for x in text.split())
    if len(parts) != len(default):
        raise ValueError(f"expected {len(default)} numbers, got {text!r}")
    return parts


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert URDF XYZ Euler angles (roll, pitch, yaw) to MuJoCo quat (w, x, y, z)."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _origin_attrs(origin: ET.Element | None) -> dict[str, str]:
    if origin is None:
        return {}
    xyz = _vec(origin.attrib.get("xyz"), (0.0, 0.0, 0.0))
    rpy = _vec(origin.attrib.get("rpy"), (0.0, 0.0, 0.0))
    quat = _rpy_to_quat_wxyz(*rpy)
    attrs: dict[str, str] = {}
    if any(abs(v) > 1e-12 for v in xyz):
        attrs["pos"] = " ".join(f"{v:.8g}" for v in xyz)
    if abs(quat[0] - 1.0) > 1e-12 or any(abs(v) > 1e-12 for v in quat[1:]):
        attrs["quat"] = " ".join(f"{v:.8g}" for v in quat)
    return attrs


def _fmt(value: float) -> str:
    return f"{value:.8g}"


def urdf_to_mjcf(urdf_path: Path, driven_joints: tuple[str, ...] | None = None) -> tuple[str, dict]:
    """Return ``(mjcf_xml, stats)`` for the given URDF."""
    root = ET.parse(urdf_path).getroot()
    links = {link.attrib["name"]: link for link in root.findall("link")}
    joints = root.findall("joint")
    children: dict[str, list[ET.Element]] = {}
    parent_of: dict[str, str] = {}
    effort_by_joint: dict[str, float] = {}
    for joint in joints:
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            raise ValueError(f"joint {joint.attrib['name']} is missing parent/child")
        p_name, c_name = parent.attrib["link"], child.attrib["link"]
        children.setdefault(p_name, []).append(joint)
        if c_name in parent_of:
            raise ValueError(f"link {c_name} has multiple parents")
        parent_of[c_name] = p_name
        if joint.attrib["type"] == "revolute":
            limit = joint.find("limit")
            if limit is None:
                raise ValueError(f"revolute joint {joint.attrib['name']} has no limit")
            effort_by_joint[joint.attrib["name"]] = float(limit.attrib["effort"])

    roots = [name for name in links if name not in parent_of]
    if len(roots) != 1:
        raise ValueError(f"expected one root link, found {roots}")

    stats = {"links": len(links), "hinge_joints": 0, "fixed_joints": 0, "geoms": 0, "skipped_dae": 0}
    actuators = ET.Element("actuator")

    def build_body(link_name: str) -> ET.Element:
        link = links[link_name]
        body = ET.Element("body", {"name": link_name})

        inertial = link.find("inertial")
        if inertial is not None:
            mass = inertial.find("mass")
            inertia = inertial.find("inertia")
            if mass is not None and inertia is not None:
                origin = inertial.find("origin")
                if origin is not None and any(abs(v) > 1e-9 for v in _vec(origin.attrib.get("rpy"), (0.0, 0.0, 0.0))):
                    raise ValueError(
                        f"link {link_name}: rotated <inertial> frame is unsupported; "
                        "rotate the inertia tensor into the link frame first"
                    )
                attrs = _origin_attrs(origin)
                attrs.setdefault("pos", "0 0 0")  # MuJoCo requires <inertial pos>
                attrs["mass"] = _fmt(float(mass.attrib["value"]))
                # URDF order: (ixx, ixy, ixz, iyy, iyz, izz)
                # MuJoCo fullinertia order: (ixx, iyy, izz, ixy, ixz, iyz)
                attrs["fullinertia"] = " ".join(
                    _fmt(float(inertia.attrib[key])) for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
                )
                ET.SubElement(body, "inertial", attrs)

        for idx, collision in enumerate(link.findall("collision")):
            geometry = collision.find("geometry")
            if geometry is None or len(geometry) == 0:
                continue
            shape = geometry[0]
            tag = shape.tag
            attrs = _origin_attrs(collision.find("origin"))
            attrs["name"] = f"col_{link_name}_{idx}"
            if tag == "sphere":
                attrs["type"] = "sphere"
                attrs["size"] = _fmt(float(shape.attrib["radius"]))
            elif tag == "box":
                half = [0.5 * float(v) for v in shape.attrib["size"].split()]
                attrs["type"] = "box"
                attrs["size"] = " ".join(_fmt(v) for v in half)
            elif tag == "cylinder":
                attrs["type"] = "cylinder"
                attrs["size"] = f"{_fmt(float(shape.attrib['radius']))} {_fmt(0.5 * float(shape.attrib['length']))}"
            else:
                stats["skipped_dae"] += 1
                continue
            attrs["rgba"] = "0.62 0.66 0.72 1"
            ET.SubElement(body, "geom", attrs)
            stats["geoms"] += 1

        for joint in children.get(link_name, []):
            j_name = joint.attrib["name"]
            j_type = joint.attrib["type"]
            c_name = joint.find("child").attrib["link"]  # type: ignore[union-attr]
            child_body = build_body(c_name)
            child_body.attrib.update(_origin_attrs(joint.find("origin")))

            if j_type == "revolute":
                axis = _vec(
                    joint.find("axis").attrib.get("xyz") if joint.find("axis") is not None else None,  # type: ignore[union-attr]
                    (1.0, 0.0, 0.0),
                )
                norm = math.sqrt(sum(v * v for v in axis))
                if norm < 1e-12:
                    raise ValueError(f"zero-length axis on joint {j_name}")
                axis = tuple(v / norm for v in axis)
                limit = joint.find("limit")
                if limit is None:
                    raise ValueError(f"revolute joint {j_name} has no limit")
                lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                j_attrs = {
                    "name": j_name,
                    "type": "hinge",
                    "axis": " ".join(_fmt(v) for v in axis),
                    "range": f"{_fmt(lower)} {_fmt(upper)}",
                    "limited": "true",
                }
                ET.SubElement(child_body, "joint", j_attrs)
                stats["hinge_joints"] += 1
            elif j_type == "fixed":
                stats["fixed_joints"] += 1
            else:
                raise ValueError(f"unsupported URDF joint type {j_type!r} on {j_name}")

            body.append(child_body)

        return body

    worldbody = ET.Element("worldbody")
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": "20 20 0.1",
            "friction": "1.0 0.005 0.0001",
            "rgba": "0.85 0.85 0.85 1",
        },
    )
    root_body = build_body(roots[0])
    ET.SubElement(root_body, "freejoint", {"name": "root"})
    worldbody.append(root_body)

    actuator_order = driven_joints if driven_joints is not None else tuple(effort_by_joint)
    for j_name in actuator_order:
        if j_name not in effort_by_joint:
            continue
        effort = effort_by_joint[j_name]
        ET.SubElement(
            actuators,
            "motor",
            {
                "name": f"motor_{j_name}",
                "joint": j_name,
                "ctrllimited": "true",
                "ctrlrange": f"{_fmt(-effort)} {_fmt(effort)}",
                "forcerange": f"{_fmt(-effort)} {_fmt(effort)}",
                "gear": "1",
            },
        )

    mujoco = ET.Element("mujoco", {"model": urdf_path.stem})
    ET.SubElement(mujoco, "compiler", {"angle": "radian"})
    ET.SubElement(mujoco, "option", {"timestep": "0.002", "gravity": "0 0 -9.81"})
    defaults = ET.SubElement(mujoco, "default")
    ET.SubElement(defaults, "joint", {"damping": "0", "armature": "0"})
    ET.SubElement(defaults, "geom", {"friction": "1.0 0.005 0.0001"})
    mujoco.append(worldbody)
    mujoco.append(actuators)

    ET.indent(mujoco, space="  ")
    xml = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(mujoco, encoding="unicode") + "\n"
    return xml, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF_25DOF_PATH, help="Input official URDF path.")
    parser.add_argument("--out", type=Path, default=DEFAULT_MJCF_PATH, help="Output MJCF path.")
    args = parser.parse_args()

    if not args.urdf.is_file():
        print(f"[ERROR] URDF not found: {args.urdf}\nRun: python scripts/fetch_assets.py --variant 25dof")
        return 1

    xml, stats = urdf_to_mjcf(args.urdf, T800PRO_25DOF_JOINT_NAMES)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(xml, encoding="utf-8")
    print(f"[OK] wrote {args.out}")
    print(
        f"[INFO] links={stats['links']} hinge={stats['hinge_joints']} fixed={stats['fixed_joints']} "
        f"collision_geoms={stats['geoms']} skipped_dae_meshes={stats['skipped_dae']}"
    )
    if stats["hinge_joints"] != len(T800PRO_25DOF_JOINT_NAMES):
        print(
            f"[WARN] expected {len(T800PRO_25DOF_JOINT_NAMES)} driven hinge joints, "
            f"found {stats['hinge_joints']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
