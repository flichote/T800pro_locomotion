#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a trained T800 Pro policy and export TorchScript / ONNX (Isaac Lab 3.1).

Isaac Lab 3.1's unified RSL-RL play backend automatically exports
``policy.pt`` and ``policy.onnx`` into ``<run_dir>/exported/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cli_args  # noqa: E402

from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run RSL-RL playback and policy export with normalized arguments."""
    args = sys.argv[1:] if argv is None else list(argv)
    args = cli_args.ensure_task(args, cli_args.DEFAULT_PLAY_TASK)
    return run_play_cli(cli_args.normalize_play_args(args))


if __name__ == "__main__":
    raise SystemExit(main())
