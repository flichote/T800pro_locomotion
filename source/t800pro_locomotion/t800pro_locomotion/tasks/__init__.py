# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Task package discovered by Isaac Lab's extension importer."""

from isaaclab_tasks.utils import import_packages

_BLACKLIST_PKGS = ["utils", ".mdp", ".agents"]
import_packages(__name__, _BLACKLIST_PKGS)
