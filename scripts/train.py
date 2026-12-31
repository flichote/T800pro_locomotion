#!/usr/bin/env python3
# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Train an RSL-RL PPO locomotion policy for the ENGINEAI T800 Pro (Isaac Lab 3.1).

Thin wrapper around Isaac Lab 3.1's unified ``run_train_cli`` that registers the
T800 Pro Gym tasks via ``--external_callback`` and accepts the project's legacy
``--headless`` / ``--load_run`` flags.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cli_args  # noqa: E402

from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run RSL-RL training with normalized arguments."""
    args = sys.argv[1:] if argv is None else list(argv)
    args = cli_args.ensure_task(args, cli_args.DEFAULT_TRAIN_TASK)
    return run_train_cli(cli_args.normalize_train_args(args))


if __name__ == "__main__":
    raise SystemExit(main())
