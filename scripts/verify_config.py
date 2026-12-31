#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Static self-check of the T800 Pro joint spec (runs without Isaac Lab).

Optionally validates against the official URDF files downloaded by
``scripts/fetch_assets.py``.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "source" / "t800pro_locomotion"))

from t800pro_locomotion.assets import joint_spec as spec  # noqa: E402


def urdf_revolute_joints(urdf_path: Path) -> list[str]:
    root = ET.parse(urdf_path).getroot()
    return [j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") == "revolute"]


def check_spec(urdf_check: bool = True) -> int:
    errors: list[str] = []

    for label, names in (("25dof", spec.T800PRO_25DOF_JOINT_NAMES), ("43dof", spec.T800PRO_43DOF_JOINT_NAMES)):
        if len(set(names)) != len(names):
            errors.append(f"{label}: duplicate joint names")

    if not set(spec.T800PRO_25DOF_JOINT_NAMES).issubset(spec.T800PRO_43DOF_JOINT_NAMES):
        errors.append("25DOF joints are not a subset of 43DOF joints")

    # Every active joint must be matched by exactly one action-scale pattern.
    for name in spec.T800PRO_25DOF_JOINT_NAMES:
        matches = [pat for pat in spec.T800PRO_ACTION_SCALE if re.fullmatch(pat, name)]
        if len(matches) != 1:
            errors.append(f"action scale: {name} matched {len(matches)} patterns ({matches})")

    # Default pose covers every joint of the full model.
    missing_default = set(spec.T800PRO_43DOF_JOINT_NAMES) - set(spec.T800PRO_DEFAULT_JOINT_POS)
    if missing_default:
        errors.append(f"default joint pos missing: {sorted(missing_default)}")

    # Mirror pairs must cover each paired limb joint exactly once and agree with the default pose.
    seen: set[str] = set()
    for left, right, sign in spec.T800PRO_MIRROR_PAIRS:
        if sign not in (-1, 1):
            errors.append(f"invalid mirror sign for {left}/{right}: {sign}")
        for name in (left, right):
            if name not in spec.T800PRO_25DOF_JOINT_NAMES:
                errors.append(f"mirror pair joint not in 25DOF spec: {name}")
            if name in seen:
                errors.append(f"mirror pair joint used twice: {name}")
            seen.add(name)
        q_l = spec.T800PRO_DEFAULT_JOINT_POS.get(left, 0.0)
        q_r = spec.T800PRO_DEFAULT_JOINT_POS.get(right, 0.0)
        if abs(q_l - sign * q_r) > 1e-6:
            errors.append(f"default pose not symmetric: {left}={q_l}, {right}={q_r}, sign={sign}")

    # Optional URDF cross-check against official model description.
    if urdf_check:
        for label, expected, urdf_path in (
            ("25dof", spec.T800PRO_25DOF_JOINT_NAMES, spec.URDF_25DOF_PATH),
            ("43dof", spec.T800PRO_43DOF_JOINT_NAMES, spec.URDF_43DOF_PATH),
        ):
            if not urdf_path.is_file():
                print(f"[SKIP] {label} URDF not downloaded: {urdf_path}")
                continue
            actual = urdf_revolute_joints(urdf_path)
            if actual != list(expected):
                errors.append(f"{label} URDF joint list differs from spec:\n  URDF={actual}\n  SPEC={list(expected)}")
            else:
                print(f"[OK] {label} URDF matches spec ({len(actual)} revolute joints)")

    for label, path in (("25dof", spec.USD_25DOF_PATH), ("43dof", spec.USD_43DOF_PATH)):
        if path.is_file():
            variant_dir = path.parents[1]
            total_mb = sum(p.stat().st_size for p in variant_dir.rglob("*") if p.is_file()) / 1e6
            status = f"OK (variant assets {total_mb:.1f} MB)"
        else:
            status = "MISSING (run scripts/fetch_assets.py)"
        print(f"[INFO] {label} USD: {status}")

    if errors:
        print("\n[FAIL] Configuration errors:")
        for err in errors:
            print("  -", err)
        return 1

    print(
        f"[PASS] spec OK | 25DOF={len(spec.T800PRO_25DOF_JOINT_NAMES)} "
        f"43DOF={len(spec.T800PRO_43DOF_JOINT_NAMES)} "
        f"action_dims={len(spec.T800PRO_25DOF_JOINT_NAMES)} "
        f"policy_obs_dims={3 + 3 + 3 + 3 + 25 + 25 + 25}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-urdf", action="store_true", help="Skip URDF cross-check.")
    args = parser.parse_args()
    return check_spec(urdf_check=not args.no_urdf)


if __name__ == "__main__":
    raise SystemExit(main())
