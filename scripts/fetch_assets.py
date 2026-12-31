#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Fetch official ENGINEAI T800 Pro URDF/USD assets into ``assets/t800pro``.

Source: https://github.com/engineai-robotics/engineai_robotics_description

The official repository hosts a ready-to-use USD for ``t800pro_25dof``
(~80 MB payload, including ``configuration/serial_t800pro_base.usd``) and a
URDF for ``t800pro_43dof``. Assets are gitignored so this repository stays light.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets" / "t800pro"
UPSTREAM_REPO = "https://github.com/engineai-robotics/engineai_robotics_description.git"

VARIANTS = {
    "25dof": "t800pro/t800pro_25dof",
    "43dof": "t800pro/t800pro_43dof",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(target: Path) -> None:
    lines = []
    for path in sorted(target.rglob("*")):
        if path.is_file():
            lines.append(f"{sha256_file(path)}  {path.relative_to(target).as_posix()}")
    (target / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fetch(ref: str, variants: list[str], force: bool) -> int:
    with tempfile.TemporaryDirectory(prefix="t800pro_assets_") as tmp:
        checkout = Path(tmp) / "description"
        print(f"[INFO] Cloning {UPSTREAM_REPO} (depth=1, ref={ref}) ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", ref, UPSTREAM_REPO, str(checkout)],
            check=True,
        )

        for variant in variants:
            src = checkout / VARIANTS[variant]
            dst = ASSETS_DIR / Path(VARIANTS[variant]).name
            if not src.is_dir():
                print(f"[ERROR] Upstream directory missing: {src}", file=sys.stderr)
                return 1
            if dst.exists():
                if not force:
                    print(f"[INFO] Keeping existing {dst} (use --force to overwrite)")
                    continue
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            write_manifest(dst)
            print(f"[OK] {variant}: {dst}")

            usd = dst / "usd" / "serial_t800pro.usd"
            urdf = dst / "urdf" / "serial_t800pro.urdf"
            if urdf.is_file():
                print(f"     URDF: {urdf}")
            if usd.is_file():
                total_mb = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e6
                print(f"     USD : {usd} (total assets {total_mb:.1f} MB)")
            elif variant == "25dof":
                print("[WARN] 25DOF USD missing; check upstream branch/ref.", file=sys.stderr)

    print("[DONE] Assets ready. Verify with: python scripts/verify_config.py")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="master", help="Branch or tag of the upstream description repo.")
    parser.add_argument(
        "--variant",
        choices=["25dof", "43dof", "both"],
        default="25dof",
        help="Which T800 Pro model to download (25dof has an official USD).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing local assets.")
    args = parser.parse_args()
    variants = ["25dof", "43dof"] if args.variant == "both" else [args.variant]
    return fetch(args.ref, variants, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
