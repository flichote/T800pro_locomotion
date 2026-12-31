# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""CLI helpers adapting legacy arguments to Isaac Lab 3.1's unified entrypoints.

Isaac Lab 3.1 replaced ``hydra_task_config`` with ``run_train_cli`` /
``run_play_cli``, removed ``--headless`` (no ``--viz`` means headless), and
unified checkpoint selection under ``--checkpoint``. These helpers keep the
project's earlier commands working without changing the underlying 3.1 API.
"""

from __future__ import annotations

from pathlib import Path

EXTERNAL_CALLBACK = "t800pro_locomotion.register_tasks"
"""Dotted callable used by Isaac Lab 3.1's ``--external_callback`` flag."""

DEFAULT_TRAIN_TASK = "Isaac-Velocity-Flat-T800Pro"
DEFAULT_PLAY_TASK = "Isaac-Velocity-Flat-T800Pro-Play"
DEFAULT_RL_LIBRARY = "rsl_rl"


def ensure_task(argv: list[str], default: str) -> list[str]:
    """Insert the default task name when the caller did not pass ``--task``."""
    if any(token == "--task" or token.startswith("--task=") for token in argv):
        return list(argv)
    return ["--task", default, *argv]


def ensure_rl_library(argv: list[str], default: str = DEFAULT_RL_LIBRARY) -> list[str]:
    """Insert ``--rl_library`` when the caller did not select a backend.

    Isaac Lab 3.1's ``run_train_cli`` / ``run_play_cli`` require ``--rl_library``
    explicitly, even when the task registers a ``default_agent``. This wrapper
    defaults to ``rsl_rl`` so project commands stay short, while an explicit
    ``--rl_library <backend>`` is respected.
    """
    if any(token == "--rl_library" or token.startswith("--rl_library=") for token in argv):
        return list(argv)
    return ["--rl_library", default, *argv]


def inject_external_callback(argv: list[str]) -> list[str]:
    """Ensure the T800 Pro Gym tasks are registered before config resolution."""
    if any(token == "--external_callback" or token.startswith("--external_callback=") for token in argv):
        return list(argv)
    return ["--external_callback", EXTERNAL_CALLBACK, *argv]


def _take_value(argv: list[str], flag: str) -> tuple[list[str], str | None]:
    """Remove ``flag <value>`` (or ``--flag=<value>``) and return its value."""
    out: list[str] = []
    value: str | None = None
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == flag and i + 1 < len(argv):
            value = argv[i + 1]
            i += 2
            continue
        if token.startswith(flag + "="):
            value = token.split("=", 1)[1]
            i += 1
            continue
        out.append(token)
        i += 1
    return out, value


def normalize_train_args(argv: list[str]) -> list[str]:
    """Map legacy train flags to Isaac Lab 3.1 unified CLI arguments."""
    args = [token for token in argv if token != "--headless"]
    args, load_run = _take_value(args, "--load_run")
    args, checkpoint = _take_value(args, "--checkpoint")
    has_resume = "--resume" in args
    args = [token for token in args if token != "--resume"]

    if load_run is not None:
        resolved = str(Path(load_run) / checkpoint) if checkpoint and not Path(checkpoint).is_absolute() else (
            checkpoint or load_run
        )
        args += ["--checkpoint", resolved]
    elif checkpoint is not None:
        args += ["--checkpoint", checkpoint]
    elif has_resume:
        args += ["--checkpoint", "latest"]

    return ensure_rl_library(inject_external_callback(args))


def normalize_play_args(argv: list[str]) -> list[str]:
    """Map legacy play flags to Isaac Lab 3.1 unified CLI arguments."""
    args = [token for token in argv if token != "--headless"]
    args = [token.replace("--real_time", "--real-time") for token in args]
    args, load_run = _take_value(args, "--load_run")
    args, checkpoint = _take_value(args, "--checkpoint")

    if load_run is not None:
        resolved = str(Path(load_run) / checkpoint) if checkpoint and not Path(checkpoint).is_absolute() else (
            checkpoint or load_run
        )
        args += ["--checkpoint", resolved]
    elif checkpoint is not None:
        args += ["--checkpoint", checkpoint]

    return ensure_rl_library(inject_external_callback(args))
