#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Convert the T800 Pro 43-DOF URDF into a USD asset using Isaac Lab 3.1.

Only the 25-DOF model ships with an official USD. To use the full 43-DOF model
(with wrists and dexterous hands), convert its URDF first:

    export ISAACLAB_PATH=/path/to/IsaacLab   # v3.1.0 checkout with `uv sync --extra isaacsim`
    python scripts/convert_urdf_to_usd.py --variant 43dof

Isaac Lab 3.1 removed ``isaaclab.sh``; this script invokes the converter via
``uv run`` inside the Isaac Lab checkout. The 3.1 converter writes
``<output>/<robot_name>/<robot_name>.usda``; the resulting path is printed so
you can point ``assets/joint_spec.py:USD_43DOF_PATH`` at it if needed.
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
    args, extra_args = parser.parse_known_args()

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
    if not urdf.is_file():
        print(f"[ERROR] URDF missing: {urdf}. Run scripts/fetch_assets.py first.", file=sys.stderr)
        return 1
    usd_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "uv",
        "run",
        "--directory",
        str(isaaclab),
        "--extra",
        "isaacsim",
        "python",
        str(converter),
        str(urdf),
        str(usd_dir),
        "--joint-target-type",
        "position",
    ]
    if args.merge_joints:
        cmd.append("--merge-joints")
    cmd.extend(extra_args)

    print("[INFO]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    outputs = sorted(usd_dir.rglob("*.usd*"))
    print("[OK] USD output directory:", usd_dir)
    for path in outputs:
        print("    ", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
