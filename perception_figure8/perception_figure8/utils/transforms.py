"""Small transform helpers shared by geometry and trajectory code."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def normalize_vector(vector: FloatArray, *, name: str = "vector") -> FloatArray:
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError(f"{name} must be non-zero")
    return arr / norm


def yaw_to_gate_axes(yaw_rad: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return right, up, normal unit vectors for a vertical gate plane."""

    normal = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(up, normal)
    return normalize_vector(right, name="right"), up, normalize_vector(normal, name="normal")


def yaw_from_tangent(tangent_world: FloatArray) -> float:
    tangent = normalize_vector(np.asarray(tangent_world, dtype=np.float64), name="tangent_world")
    return float(np.arctan2(tangent[1], tangent[0]))


def yaw_to_quat_xyzw(yaw_rad: float) -> FloatArray:
    """Return a yaw-only quaternion in Crazyflow's xyzw convention."""

    half = float(yaw_rad) / 2.0
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float64)


def rotation_matrix_to_quat_wxyz(rotation: FloatArray) -> FloatArray:
    """Convert a 3x3 rotation matrix to a MuJoCo wxyz quaternion."""

    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {matrix.shape}")

    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (matrix[2, 1] - matrix[1, 2]) / scale
        qy = (matrix[0, 2] - matrix[2, 0]) / scale
        qz = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        axis = int(np.argmax(np.diag(matrix)))
        if axis == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            qw = (matrix[2, 1] - matrix[1, 2]) / scale
            qx = 0.25 * scale
            qy = (matrix[0, 1] + matrix[1, 0]) / scale
            qz = (matrix[0, 2] + matrix[2, 0]) / scale
        elif axis == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            qw = (matrix[0, 2] - matrix[2, 0]) / scale
            qx = (matrix[0, 1] + matrix[1, 0]) / scale
            qy = 0.25 * scale
            qz = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            qw = (matrix[1, 0] - matrix[0, 1]) / scale
            qx = (matrix[0, 2] + matrix[2, 0]) / scale
            qy = (matrix[1, 2] + matrix[2, 1]) / scale
            qz = 0.25 * scale

    quat = np.array([qw, qx, qy, qz], dtype=np.float64)
    return normalize_vector(quat, name="quat_wxyz")


def mujoco_camera_world_to_cv(
    points_world: FloatArray,
    camera_position_world: FloatArray,
    camera_xmat_world: FloatArray,
) -> FloatArray:
    """Transform world points to an OpenCV camera frame.

    MuJoCo camera local axes use x right, y up, and -z forward. OpenCV uses
    x right, y down, and +z forward.
    """

    points = np.asarray(points_world, dtype=np.float64)
    single = points.ndim == 1
    points_2d = points.reshape(1, 3) if single else points
    if points_2d.ndim != 2 or points_2d.shape[1] != 3:
        raise ValueError(f"points_world must have shape (3,) or (N, 3), got {points.shape}")

    cam_pos = np.asarray(camera_position_world, dtype=np.float64).reshape(3)
    cam_xmat = np.asarray(camera_xmat_world, dtype=np.float64).reshape(3, 3)
    local_mj = (points_2d - cam_pos) @ cam_xmat
    local_cv = np.column_stack([local_mj[:, 0], -local_mj[:, 1], -local_mj[:, 2]])
    return local_cv[0] if single else local_cv


def cv_to_mujoco_camera_world(
    points_cv: FloatArray,
    camera_position_world: FloatArray,
    camera_xmat_world: FloatArray,
) -> FloatArray:
    """Transform OpenCV camera-frame points into world coordinates."""

    points = np.asarray(points_cv, dtype=np.float64)
    single = points.ndim == 1
    points_2d = points.reshape(1, 3) if single else points
    if points_2d.ndim != 2 or points_2d.shape[1] != 3:
        raise ValueError(f"points_cv must have shape (3,) or (N, 3), got {points.shape}")

    cam_pos = np.asarray(camera_position_world, dtype=np.float64).reshape(3)
    cam_xmat = np.asarray(camera_xmat_world, dtype=np.float64).reshape(3, 3)
    local_mj = np.column_stack([points_2d[:, 0], -points_2d[:, 1], -points_2d[:, 2]])
    world = cam_pos + local_mj @ cam_xmat.T
    return world[0] if single else world
