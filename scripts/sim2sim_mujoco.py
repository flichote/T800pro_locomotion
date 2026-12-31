#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Verify an Isaac Lab trained T800 Pro policy in MuJoCo (Sim2Sim).

Use a separate Python environment from Isaac Lab (MuJoCo + ONNX Runtime only)::

    python -m pip install "mujoco>=4.0" onnxruntime
    python scripts/urdf_to_mjcf.py
    python scripts/sim2sim_mujoco.py \
        --policy logs/rsl_rl/t800pro_flat/<run>/exported/policy.onnx \
        --headless --steps 1000 --vx 1.0

The exported policy from ``scripts/play.py`` (``policy.onnx`` or ``policy.pt``)
consumes the same 87-dim observation and produces the same 25-dim action as the
Isaac Lab environment. This script is a *sanity check across physics engines*,
not a guarantee of real-robot safety.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "source" / "t800pro_locomotion"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from t800pro_locomotion.assets.joint_spec import T800PRO_25DOF_JOINT_NAMES, URDF_25DOF_PATH  # noqa: E402
from t800pro_locomotion.deploy import default_sim2sim_config, load_policy  # noqa: E402
from t800pro_locomotion.deploy.mujoco_env import T800ProMujocoEnv  # noqa: E402
from urdf_to_mjcf import DEFAULT_MJCF_PATH, urdf_to_mjcf  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Exported policy (.onnx or .pt).")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF_PATH, help="T800 Pro 25DOF MJCF path.")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=URDF_25DOF_PATH,
        help="Official URDF used to auto-generate --mjcf if that file is missing.",
    )
    parser.add_argument("--steps", type=int, default=1000, help="Policy steps (50 Hz; 1000 = 20 s).")
    parser.add_argument("--vx", type=float, default=1.0, help="Forward velocity command (m/s).")
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral velocity command (m/s).")
    parser.add_argument("--wz", type=float, default=0.0, help="Yaw-rate command (rad/s).")
    parser.add_argument("--headless", action="store_true", help="Do not open the MuJoCo viewer.")
    parser.add_argument("--realtime", action="store_true", help="Throttle headless simulation to real time.")
    parser.add_argument("--log", type=Path, default=None, help="Optional CSV path for step telemetry.")
    return parser.parse_args()


def _ensure_mjcf(args: argparse.Namespace) -> Path:
    if args.mjcf.is_file():
        return args.mjcf
    if not args.urdf.is_file():
        raise FileNotFoundError(
            f"Neither MJCF ({args.mjcf}) nor URDF ({args.urdf}) exists.\n"
            "Run: python scripts/fetch_assets.py --variant 25dof"
        )
    print(f"[INFO] MJCF missing; generating from official URDF: {args.mjcf}")
    xml, stats = urdf_to_mjcf(args.urdf, T800PRO_25DOF_JOINT_NAMES)
    args.mjcf.parent.mkdir(parents=True, exist_ok=True)
    args.mjcf.write_text(xml, encoding="utf-8")
    print(
        f"[INFO] generated {stats['hinge_joints']} hinges, {stats['geoms']} collision geoms, "
        f"skipped {stats['skipped_dae']} .dae meshes"
    )
    return args.mjcf


def main() -> int:
    args = _parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")

    mjcf_path = _ensure_mjcf(args)
    config = default_sim2sim_config()
    policy = load_policy(args.policy)
    env = T800ProMujocoEnv(mjcf_path, config=config, command=(args.vx, args.vy, args.wz))
    obs = env.observation()
    if obs.shape != (config.observation_dim,):
        raise RuntimeError(f"observation dim mismatch: {obs.shape} vs ({config.observation_dim},)")

    import mujoco

    print(f"[INFO] MuJoCo {mujoco.__version__} | policy: {args.policy}")
    print(f"[INFO] control_dt: {config.control_dt * 1000:.1f} ms ({1.0 / config.control_dt:.1f} Hz) "
          f"| sim_dt: {config.sim_dt * 1000:.1f} ms | substeps: {config.substeps}")
    print(f"[INFO] command vx/vy/wz: {args.vx:.3f} / {args.vy:.3f} / {args.wz:.3f} | initial height: {env.base_height:.3f} m")

    heights: list[float] = []
    actual_vx: list[float] = []
    actual_vy: list[float] = []
    actual_wz: list[float] = []
    fall_step: int | None = None
    csv_file = args.log.open("w", newline="", encoding="utf-8") if args.log else None
    writer = csv.writer(csv_file) if csv_file else None
    if writer:
        writer.writerow(["step", "height_m", "vx", "vy", "wz", "max_abs_torque_Nm"])

    wall_start = time.perf_counter()
    viewer = None
    if not args.headless:
        viewer = mujoco.viewer.launch_passive(env.model, env.data)

    try:
        for step in range(args.steps):
            loop_start = time.perf_counter()
            action = policy.act(obs)
            if action.shape != (config.action_dim,):
                raise RuntimeError(f"action dim mismatch: {action.shape} vs ({config.action_dim},)")
            fallen = env.step(action)
            obs = env.observation()
            vel = env.base_linear_velocity_body
            ang = env.base_angular_velocity_body
            heights.append(env.base_height)
            actual_vx.append(float(vel[0]))
            actual_vy.append(float(vel[1]))
            actual_wz.append(float(ang[2]))
            if writer:
                writer.writerow([step, f"{env.base_height:.5f}", f"{vel[0]:.5f}",
                                 f"{vel[1]:.5f}", f"{ang[2]:.5f}", f"{env.max_torque:.2f}"])
            if viewer is not None:
                viewer.sync()
            if fallen and fall_step is None:
                fall_step = step
                print(f"[WARN] fall detected at step {step} (height {env.base_height:.3f} m < {config.fall_height} m)")
            if args.headless and args.realtime:
                remaining = config.control_dt - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        if viewer is not None:
            viewer.close()
        if csv_file is not None:
            csv_file.close()

    elapsed = time.perf_counter() - wall_start
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    print("--- Sim2Sim summary ---")
    print(f"steps: {args.steps} | wall time: {elapsed:.2f} s | speed: {args.steps / max(elapsed, 1e-6):.1f} steps/s")
    print(f"height: start={heights[0]:.3f} m min={min(heights):.3f} m end={heights[-1]:.3f} m")
    print(f"mean velocity: vx={mean(actual_vx):.3f} (cmd {args.vx:.3f}), "
          f"vy={mean(actual_vy):.3f} (cmd {args.vy:.3f}), "
          f"wz={mean(actual_wz):.3f} (cmd {args.wz:.3f}) rad/s")
    print(f"max |torque|: {env.max_torque:.1f} N·m (URDF effort cap {config.effort_limit.max():.0f} N·m)")
    if fall_step is None:
        print("[PASS] policy stayed above fall_height for the full rollout (MuJoCo only; not real-robot proof).")
        return 0
    print(f"[FAIL] policy fell at step {fall_step}; check USD/MJCF contact, PD gains and observation scaling.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
