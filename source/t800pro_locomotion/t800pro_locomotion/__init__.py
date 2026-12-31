# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.1 extension for ENGINEAI T800 Pro locomotion training.

Importing this package inside an Isaac Lab environment registers all Gym tasks.
Outside Isaac Lab (e.g. ``scripts/verify_config.py`` and unit tests), only the
pure-Python joint specification is used.
"""

_REGISTERED = False


def register_tasks() -> None:
    """Import the task package so its Gym environments are registered.

    Used as the ``--external_callback`` target for Isaac Lab 3.1's unified
    ``isaaclab train`` / ``isaaclab play`` CLI (which resolves the callback as
    ``module.path.callable`` with ``.`` as separator).
    """
    global _REGISTERED
    if _REGISTERED:
        return
    from . import tasks  # noqa: F401

    _REGISTERED = True


try:
    import isaaclab as _isaaclab  # noqa: F401
except ImportError:
    pass
else:
    register_tasks()
