# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Offline checks for Isaac Lab 3.1 API alignment and CLI compatibility."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import cli_args  # noqa: E402

REMOVED_2X_APIS = (
    "isaaclab_tasks.manager_based.locomotion.velocity",
    "AdditiveUniformNoiseCfg",
    "RslRlPpoActorCriticCfg",
    "@hydra_task_config",
    "from isaaclab_tasks.utils.hydra import hydra_task_config",
    "effort_limit_sim",
    "velocity_limit_sim",
    "from isaaclab.app import AppLauncher",
)


def _python_sources() -> list[Path]:
    return [
        *sorted((REPO_ROOT / "source").rglob("*.py")),
        *sorted((REPO_ROOT / "scripts").rglob("*.py")),
    ]


def test_no_removed_isaaclab_2x_apis_in_sources():
    offenders = []
    for path in _python_sources():
        text = path.read_text(encoding="utf-8")
        for api in REMOVED_2X_APIS:
            if api in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {api}")
    assert not offenders, "Removed Isaac Lab 2.x APIs found:\n" + "\n".join(offenders)


def test_registered_task_ids_follow_31_convention():
    text = (REPO_ROOT / "source/t800pro_locomotion/t800pro_locomotion/tasks/locomotion/velocity/__init__.py").read_text(
        encoding="utf-8"
    )
    for task in (
        "Isaac-Velocity-Flat-T800Pro",
        "Isaac-Velocity-Flat-T800Pro-Play",
        "Isaac-Velocity-Rough-T800Pro",
        "Isaac-Velocity-Rough-T800Pro-Play",
    ):
        assert f'id="{task}"' in text
    assert '"default_agent": "rsl_rl"' in text
    assert "-v0" not in text


def test_cli_callback_and_default_task_injection():
    args = cli_args.normalize_train_args(cli_args.ensure_task([], cli_args.DEFAULT_TRAIN_TASK))
    assert args[args.index("--task") + 1] == "Isaac-Velocity-Flat-T800Pro"
    assert "--external_callback" in args
    assert cli_args.EXTERNAL_CALLBACK in args

    play = cli_args.normalize_play_args(cli_args.ensure_task([], cli_args.DEFAULT_PLAY_TASK))
    assert "--task" in play and play[play.index("--task") + 1] == "Isaac-Velocity-Flat-T800Pro-Play"
    assert cli_args.EXTERNAL_CALLBACK in play

    # Do not duplicate an explicit callback.
    custom = cli_args.normalize_play_args(["--external_callback", "my_pkg.hook"])
    assert custom.count("--external_callback") == 1
    assert "my_pkg.hook" in custom


def test_cli_defaults_to_rsl_rl_backend():
    train = cli_args.normalize_train_args(["--task", "Isaac-Velocity-Flat-T800Pro", "--max_iterations", "3000"])
    assert train.count("--rl_library") == 1
    assert train[train.index("--rl_library") + 1] == "rsl_rl"

    play = cli_args.normalize_play_args(["--task", "Isaac-Velocity-Flat-T800Pro-Play"])
    assert play.count("--rl_library") == 1
    assert play[play.index("--rl_library") + 1] == "rsl_rl"

    # Explicit backend selection must not be duplicated or overridden.
    explicit = cli_args.normalize_train_args(["--rl_library", "skrl"])
    assert explicit.count("--rl_library") == 1
    assert explicit[explicit.index("--rl_library") + 1] == "skrl"
    explicit_eq = cli_args.normalize_play_args(["--rl_library=rl_games"])
    assert sum(t == "--rl_library" or t.startswith("--rl_library=") for t in explicit_eq) == 1
    assert "--rl_library=rl_games" in explicit_eq


def test_cli_legacy_flags_are_normalized():
    train = cli_args.normalize_train_args(
        ["--num_envs", "1024", "--headless", "--resume", "--load_run", "2026-01-01_00-00-00", "--checkpoint", "model_500.pt"]
    )
    assert "--headless" not in train
    assert "--resume" not in train
    assert "--load_run" not in train
    assert "--checkpoint" in train
    assert train[train.index("--checkpoint") + 1] == "2026-01-01_00-00-00/model_500.pt"
    assert "--num_envs" in train

    train_latest = cli_args.normalize_train_args(["--headless", "--resume"])
    assert train_latest[train_latest.index("--checkpoint") + 1] == "latest"

    play = cli_args.normalize_play_args(
        ["--headless", "--real_time", "--load_run", "2026-01-01_00-00-00", "--checkpoint", "model_3000.pt"]
    )
    assert "--real-time" in play and "--real_time" not in play
    assert play[play.index("--checkpoint") + 1] == "2026-01-01_00-00-00/model_3000.pt"


def test_multi_backend_physics_presets_declared():
    cfg = (REPO_ROOT / "source/t800pro_locomotion/t800pro_locomotion/tasks/locomotion/velocity/velocity_env_cfg.py").read_text(
        encoding="utf-8"
    )
    assert "class T800ProPhysicsCfg(PresetCfg)" in cfg
    assert "isaacsim_physx = PhysxCfg()" in cfg
    assert "newton_mjwarp = NewtonCfg(" in cfg
    assert "default = isaacsim_physx" in cfg
    assert "from isaaclab_isaacsim.physics import PhysxCfg" in cfg
    assert "from isaaclab_newton.physics import" in cfg
