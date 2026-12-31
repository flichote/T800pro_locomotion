#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Convert the T800 Pro 43-DOF URDF into a USD asset using Isaac Lab.

Only the 25-DOF model ships with an official USD. To use the full 43-DOF model
(with wrists and dexterous hands), convert its URDF first:

    export ISAACLAB_PATH=/path/to/IsaacLab
    python scripts/convert_urdf_to_usd.py --variant 43dof --headless
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets" / "t800pro"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["25dof", "43dof"], default="43dof")
    parser.add_argument("--isaaclab-path", default=os.environ.get("ISAACLAB_PATH"))
    parser.add_argument("--merge-joints", action="store_true", default=True)
    args, isaaclab_args = parser.parse_known_args()

    if not args.isaaclab_path:
        print("[ERROR] Set ISAACLAB_PATH or pass --isaaclab-path /path/to/IsaacLab", file=sys.stderr)
        return 1

    isaaclab = Path(args.isaaclab_path).resolve()
    converter = isaaclab / "scripts" / "tools" / "convert_urdf.py"
    if not converter.is_file():
        print(f"[ERROR] Isaac Lab converter not found: {converter}", file=sys.stderr)
        return 1

    variant_dir = ASSETS_DIR / f"t800pro_{args.variant}"
    urdf = variant_dir / "urdf" / "serial_t800pro.urdf"
    usd_dir = variant_dir / "usd"
    usd = usd_dir / "serial_t800pro.usd"
    if not urdf.is_file():
        print(f"[ERROR] URDF missing: {urdf}. Run scripts/fetch_assets.py first.", file=sys.stderr)
        return 1
    usd_dir.mkdir(parents=True, exist_ok=True)

    launcher = isaaclab / ("isaaclab.bat" if os.name == "nt" else "isaaclab.sh")
    cmd = [
        str(launcher),
        "-p",
        str(converter),
        str(urdf),
        str(usd),
        "--joint-target-type",
        "position",
    ]
    if args.merge_joints:
        cmd.append("--merge-joints")
    if "--headless" not in isaaclab_args:
        cmd.append("--headless")
    cmd.extend(isaaclab_args)

    print("[INFO]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"[OK] USD written to: {usd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
