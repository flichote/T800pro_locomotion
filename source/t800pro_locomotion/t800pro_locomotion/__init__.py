# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab extension for ENGINEAI T800 Pro locomotion training.

Importing this package inside an Isaac Lab environment registers all Gym tasks.
Outside Isaac Lab (e.g. ``scripts/verify_config.py`` and unit tests), only the
pure-Python joint specification is used.
"""

try:
    import isaaclab as _isaaclab  # noqa: F401
except ImportError:
    pass
else:
    from . import tasks  # noqa: F401
