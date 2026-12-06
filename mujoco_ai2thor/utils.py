"""Coordinate conversion and geometry utilities for mujoco_ai2thor."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def ai2thor_to_mujoco_pos(pos: Dict[str, float]) -> np.ndarray:
    """Convert AI2-THOR Y-up {x, y, z} position to MuJoCo Z-up [x, y, z]."""
    return np.array([float(pos["x"]), float(pos["z"]), float(pos["y"])], dtype=np.float64)


def mujoco_to_ai2thor_pos(vec: np.ndarray) -> Dict[str, float]:
    """Convert MuJoCo Z-up [x, y, z] position to AI2-THOR Y-up {x, y, z}."""
    return {
        "x": float(vec[0]),
        "y": float(vec[2]),
        "z": float(vec[1]),
    }


def camera_vectors_mujoco(yaw_deg: float, horizon_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (forward, right, up) unit vectors in MuJoCo Z-up world frame.

    In AI2-THOR:
      - yaw_deg = 0 looks toward +Z_thor (+Y_mj), yaw_deg = 90 looks toward +X_thor (+X_mj).
      - horizon_deg > 0 looks downward, horizon_deg < 0 looks upward.
    """
    yaw = math.radians(yaw_deg)
    pitch = math.radians(horizon_deg)

    forward = np.array(
        [
            math.sin(yaw) * math.cos(pitch),
            math.cos(yaw) * math.cos(pitch),
            -math.sin(pitch),
        ],
        dtype=np.float64,
    )
    right = np.array([math.cos(yaw), -math.sin(yaw), 0.0], dtype=np.float64)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return forward, right, up


def camera_mat_mujoco(yaw_deg: float, horizon_deg: float) -> np.ndarray:
    """Return 3x3 rotation matrix (row-major) for MuJoCo cam_xmat from yaw and horizon.

    MuJoCo camera local axes: +X = right, +Y = up, -Z = forward (so +Z = -forward).
    """
    forward, right, up = camera_vectors_mujoco(yaw_deg, horizon_deg)
    # Columns of the rotation matrix are local X, Y, Z in world coordinates.
    return np.column_stack([right, up, -forward])


def quat_to_ai2thor_euler(quat_wxyz: np.ndarray) -> Dict[str, float]:
    """Convert MuJoCo quaternion [w, x, y, z] to approximate AI2-THOR {x, y, z} Euler degrees."""
    w, x, y, z = [float(v) for v in quat_wxyz]
    # Standard ZYX Tait-Bryan angles in MuJoCo world, then mapped to AI2-THOR axes
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.degrees(math.copysign(math.pi / 2.0, sinp))
    else:
        pitch = math.degrees(math.asin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw_mj = math.degrees(math.atan2(siny_cosp, cosy_cosp))

    return {
        "x": float(roll),
        "y": float((-yaw_mj) % 360.0),
        "z": float(pitch),
    }


def normalize_angle_deg(angle: float) -> float:
    """Normalize an angle in degrees to [0, 360)."""
    return float(angle % 360.0)
