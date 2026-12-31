# Copyright (c) 2026, T800Pro Locomotion Contributors.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-Python joint specification for the ENGINEAI T800 Pro humanoid.

Joint names, limits and link names are taken from the official
``engineai-robotics/engineai_robotics_description`` repository
(``t800pro/t800pro_25dof/urdf/serial_t800pro.urdf`` and
``t800pro/t800pro_43dof/urdf/serial_t800pro.urdf``).

Keeping this module free of Isaac Lab imports allows running the unit tests and
configuration checker on any machine, even without Isaac Sim installed.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Asset locations
# ---------------------------------------------------------------------------

# repo_root/source/t800pro_locomotion/t800pro_locomotion/assets/joint_spec.py
PROJECT_ROOT = Path(__file__).resolve().parents[4]
ASSETS_DIR = PROJECT_ROOT / "assets" / "t800pro"

USD_25DOF_PATH = ASSETS_DIR / "t800pro_25dof" / "usd" / "serial_t800pro.usd"
URDF_25DOF_PATH = ASSETS_DIR / "t800pro_25dof" / "urdf" / "serial_t800pro.urdf"
USD_43DOF_PATH = ASSETS_DIR / "t800pro_43dof" / "usd" / "serial_t800pro.usd"
URDF_43DOF_PATH = ASSETS_DIR / "t800pro_43dof" / "urdf" / "serial_t800pro.urdf"

# ---------------------------------------------------------------------------
# Joint names (exact order used for policy actions and observations)
# ---------------------------------------------------------------------------

T800PRO_25DOF_JOINT_NAMES: tuple[str, ...] = (
    "J00_HIP_PITCH_L",
    "J01_HIP_ROLL_L",
    "J02_HIP_YAW_L",
    "J03_KNEE_PITCH_L",
    "J04_ANKLE_PITCH_L",
    "J05_ANKLE_ROLL_L",
    "J06_HIP_PITCH_R",
    "J07_HIP_ROLL_R",
    "J08_HIP_YAW_R",
    "J09_KNEE_PITCH_R",
    "J10_ANKLE_PITCH_R",
    "J11_ANKLE_ROLL_R",
    "J12_TORSO_YAW",
    "J13_SHOULDER_PITCH_L",
    "J14_SHOULDER_ROLL_L",
    "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L",
    "J17_ELBOW_YAW_L",
    "J27_SHOULDER_PITCH_R",
    "J28_SHOULDER_ROLL_R",
    "J29_SHOULDER_YAW_R",
    "J30_ELBOW_PITCH_R",
    "J31_ELBOW_YAW_R",
    "J41_HEAD_PITCH",
    "J42_HEAD_YAW",
)

T800PRO_43DOF_JOINT_NAMES: tuple[str, ...] = (
    "J00_HIP_PITCH_L",
    "J01_HIP_ROLL_L",
    "J02_HIP_YAW_L",
    "J03_KNEE_PITCH_L",
    "J04_ANKLE_PITCH_L",
    "J05_ANKLE_ROLL_L",
    "J06_HIP_PITCH_R",
    "J07_HIP_ROLL_R",
    "J08_HIP_YAW_R",
    "J09_KNEE_PITCH_R",
    "J10_ANKLE_PITCH_R",
    "J11_ANKLE_ROLL_R",
    "J12_TORSO_YAW",
    "J13_SHOULDER_PITCH_L",
    "J14_SHOULDER_ROLL_L",
    "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L",
    "J17_ELBOW_YAW_L",
    "J18_WRIST_PITCH_L",
    "J19_WRIST_ROLL_L",
    "J20_THUMB_BASE_L",
    "J21_THUMB_MID_L",
    "J22_THUMB_TIP_L",
    "J23_INDEX_BASE_L",
    "J24_INDEX_TIP_L",
    "J25_MIDDLE_BASE_L",
    "J26_MIDDLE_TIP_L",
    "J27_SHOULDER_PITCH_R",
    "J28_SHOULDER_ROLL_R",
    "J29_SHOULDER_YAW_R",
    "J30_ELBOW_PITCH_R",
    "J31_ELBOW_YAW_R",
    "J32_WRIST_PITCH_R",
    "J33_WRIST_ROLL_R",
    "J34_THUMB_BASE_R",
    "J35_THUMB_MID_R",
    "J36_THUMB_TIP_R",
    "J37_INDEX_BASE_R",
    "J38_INDEX_TIP_R",
    "J39_MIDDLE_BASE_R",
    "J40_MIDDLE_TIP_R",
    "J41_HEAD_PITCH",
    "J42_HEAD_YAW",
)

T800PRO_LEG_JOINT_NAMES: tuple[str, ...] = tuple(
    name for name in T800PRO_25DOF_JOINT_NAMES if any(k in name for k in ("HIP_", "KNEE_", "ANKLE_"))
)
T800PRO_ARM_JOINT_NAMES: tuple[str, ...] = tuple(
    name for name in T800PRO_25DOF_JOINT_NAMES if any(k in name for k in ("SHOULDER_", "ELBOW_"))
)
T800PRO_HAND_JOINT_NAMES: tuple[str, ...] = tuple(
    name
    for name in T800PRO_43DOF_JOINT_NAMES
    if any(k in name for k in ("WRIST_", "THUMB_", "INDEX_", "MIDDLE_"))
)

# Body names from the official URDF (used by contact sensors / height scanner).
T800PRO_BASE_BODY = "LINK_BASE"
T800PRO_FOOT_BODIES = ("LINK_FOOT_L", "LINK_FOOT_R")
T800PRO_ANKLE_BODIES = ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R")
T800PRO_UNDESIRED_CONTACT_BODIES = (
    "LINK_BASE",
    "LINK_KNEE_PITCH.*",
    "LINK_WAIST_YAW",
    "LINK_SHOULDER_.*",
    "LINK_ELBOW_.*",
)

# ---------------------------------------------------------------------------
# Left/right mirror pairs for the symmetry reward (sign = axis mirror sign)
# ---------------------------------------------------------------------------

T800PRO_MIRROR_PAIRS: tuple[tuple[str, str, int], ...] = (
    ("J00_HIP_PITCH_L", "J06_HIP_PITCH_R", +1),
    ("J01_HIP_ROLL_L", "J07_HIP_ROLL_R", -1),
    ("J02_HIP_YAW_L", "J08_HIP_YAW_R", -1),
    ("J03_KNEE_PITCH_L", "J09_KNEE_PITCH_R", +1),
    ("J04_ANKLE_PITCH_L", "J10_ANKLE_PITCH_R", +1),
    ("J05_ANKLE_ROLL_L", "J11_ANKLE_ROLL_R", -1),
    ("J13_SHOULDER_PITCH_L", "J27_SHOULDER_PITCH_R", +1),
    ("J14_SHOULDER_ROLL_L", "J28_SHOULDER_ROLL_R", -1),
    ("J15_SHOULDER_YAW_L", "J29_SHOULDER_YAW_R", -1),
    ("J16_ELBOW_PITCH_L", "J30_ELBOW_PITCH_R", +1),
    ("J17_ELBOW_YAW_L", "J31_ELBOW_YAW_R", -1),
)

# ---------------------------------------------------------------------------
# Standing pose (rad), aligned with the ENGINEAI T800 RL walking configuration
# ---------------------------------------------------------------------------

T800PRO_DEFAULT_JOINT_POS: dict[str, float] = {
    "J00_HIP_PITCH_L": -0.06,
    "J01_HIP_ROLL_L": 0.0,
    "J02_HIP_YAW_L": 0.0,
    "J03_KNEE_PITCH_L": 0.12,
    "J04_ANKLE_PITCH_L": -0.06,
    "J05_ANKLE_ROLL_L": 0.0,
    "J06_HIP_PITCH_R": -0.06,
    "J07_HIP_ROLL_R": 0.0,
    "J08_HIP_YAW_R": 0.0,
    "J09_KNEE_PITCH_R": 0.12,
    "J10_ANKLE_PITCH_R": -0.06,
    "J11_ANKLE_ROLL_R": 0.0,
    "J12_TORSO_YAW": 0.0,
    "J13_SHOULDER_PITCH_L": 0.0,
    "J14_SHOULDER_ROLL_L": 0.15,
    "J15_SHOULDER_YAW_L": 0.0,
    "J16_ELBOW_PITCH_L": -0.25,
    "J17_ELBOW_YAW_L": 0.0,
    "J27_SHOULDER_PITCH_R": 0.0,
    "J28_SHOULDER_ROLL_R": -0.15,
    "J29_SHOULDER_YAW_R": 0.0,
    "J30_ELBOW_PITCH_R": -0.25,
    "J31_ELBOW_YAW_R": 0.0,
    "J41_HEAD_PITCH": 0.0,
    "J42_HEAD_YAW": 0.0,
    # Fixed in 25DOF model / locked during locomotion in 43DOF model.
    "J18_WRIST_PITCH_L": 0.0,
    "J19_WRIST_ROLL_L": 0.0,
    "J20_THUMB_BASE_L": 0.0,
    "J21_THUMB_MID_L": 0.0,
    "J22_THUMB_TIP_L": 0.0,
    "J23_INDEX_BASE_L": 0.0,
    "J24_INDEX_TIP_L": 0.0,
    "J25_MIDDLE_BASE_L": 0.0,
    "J26_MIDDLE_TIP_L": 0.0,
    "J32_WRIST_PITCH_R": 0.0,
    "J33_WRIST_ROLL_R": 0.0,
    "J34_THUMB_BASE_R": 0.0,
    "J35_THUMB_MID_R": 0.0,
    "J36_THUMB_TIP_R": 0.0,
    "J37_INDEX_BASE_R": 0.0,
    "J38_INDEX_TIP_R": 0.0,
    "J39_MIDDLE_BASE_R": 0.0,
    "J40_MIDDLE_TIP_R": 0.0,
}

# Action scale (rad per unit network output), ordered dict of regex -> scale.
# Keys must be matched by Isaac Lab's action manager in order, i.e. more
# specific patterns first; each joint must match exactly one pattern.
T800PRO_ACTION_SCALE: dict[str, float] = {
    "J00_HIP_PITCH_.*|J06_HIP_PITCH_.*|J03_KNEE_PITCH_.*|J09_KNEE_PITCH_.*": 0.5,
    "J04_ANKLE_PITCH_.*|J10_ANKLE_PITCH_.*": 0.5,
    "J01_HIP_ROLL_.*|J07_HIP_ROLL_.*|J02_HIP_YAW_.*|J08_HIP_YAW_.*": 0.2,
    "J05_ANKLE_ROLL_.*|J11_ANKLE_ROLL_.*": 0.2,
    "J12_TORSO_YAW": 0.2,
    ".*SHOULDER_PITCH_.*|.*SHOULDER_ROLL_.*|.*ELBOW_PITCH_.*": 0.2,
    ".*SHOULDER_YAW_.*|.*ELBOW_YAW_.*|J41_HEAD_PITCH|J42_HEAD_YAW": 0.05,
}

# ---------------------------------------------------------------------------
# Motor constants (derived from official T800 URDF limits & ENGINEAI native SDK
# rl_walking_example / engineai_rl_lab).
# ---------------------------------------------------------------------------

MOTOR_EFFORT_LIMITS: dict[str, float] = {
    "Q300H_L": 415.0,  # hip pitch / knee pitch
    "Q300H": 370.0,  # hip roll
    "Q200H": 222.0,  # hip yaw / torso yaw
    "Q50H": 160.0,  # ankle / shoulder / elbow pitch
    "Q25H": 52.0,  # elbow yaw / wrist / head
}

MOTOR_VELOCITY_LIMITS: dict[str, float] = {
    "Q300H_L": 25.96,
    "Q300H": 25.31,
    "Q200H": 23.19,
    "Q50H": 33.51,
    "Q25H": 35.2,
}

MOTOR_ARMATURE: dict[str, float] = {
    "Q300H_L": 0.2427264,
    "Q300H": 0.14110848,
    "Q200H": 0.0448737,
    "Q50H": 0.0354625,
    "Q25H": 0.00671625,
}

ACTUATOR_GAINS: dict[str, tuple[float, float]] = {
    "hip_pitch": (180.0, 5.0),
    "hip_roll": (100.0, 3.0),
    "hip_yaw": (100.0, 3.0),
    "knee_pitch": (180.0, 5.0),
    "ankle": (40.0, 0.3),
    "torso_yaw": (100.0, 5.0),
    "shoulder_pitch": (60.0, 0.3),
    "shoulder_roll": (50.0, 0.3),
    "shoulder_yaw": (50.0, 0.3),
    "elbow_pitch": (60.0, 0.3),
    "elbow_yaw": (50.0, 0.3),
    "head": (100.0, 1.0),
    "hand": (20.0, 0.2),
}
