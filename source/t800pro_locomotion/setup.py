# Copyright (c) 2026, T800Pro Locomotion Contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Setup script for the ``t800pro_locomotion`` Isaac Lab extension."""

from setuptools import find_packages, setup

setup(
    name="t800pro-locomotion",
    version="0.1.0",
    description="Isaac Lab 3.1 locomotion RL environments for the ENGINEAI T800 Pro humanoid",
    packages=find_packages(),
    python_requires=">=3.12",
    install_requires=[],
    include_package_data=True,
)
