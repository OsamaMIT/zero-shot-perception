"""OpenCV PnP pose estimation and projection helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from perception_figure8.course import gate_inner_corners_local, gate_inner_corners_world
from perception_figure8.types import CameraIntrinsics, GateSpec, PnPResult
from perception_figure8.utils.transforms import mujoco_camera_world_to_cv, yaw_to_gate_axes

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PnPConfig:
    method: str = "solvePnPRansac"
    iterations_count: int = 100
    reprojection_error_px: float = 8.0
    confidence: float = 0.99
    max_mean_reprojection_error_px: float = 6.0


def pnp_config_from_dict(data: dict[str, Any]) -> PnPConfig:
    ransac = data.get("ransac", {})
    return PnPConfig(
        method=str(data.get("method", "solvePnPRansac")),
        iterations_count=int(ransac.get("iterations_count", 100)),
        reprojection_error_px=float(ransac.get("reprojection_error_px", 8.0)),
        confidence=float(ransac.get("confidence", 0.99)),
        max_mean_reprojection_error_px=float(data.get("reprojection", {}).get("max_mean_error_px", 6.0)),
    )


def gate_object_points(gate: GateSpec) -> FloatArray:
    return gate_inner_corners_local(gate.inner_side_m)


def solve_gate_pnp(
    corners_px: NDArray[np.floating],
    gate: GateSpec,
    intrinsics: CameraIntrinsics,
    config: PnPConfig | None = None,
) -> PnPResult:
    cfg = config or PnPConfig()
    object_points = gate_object_points(gate).astype(np.float64)
    image_points = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    camera_matrix = intrinsics.camera_matrix
    dist_coeffs = intrinsics.dist_coeffs

    method = cfg.method.lower()
    inliers = None
    try:
        if method == "solvepnpransac":
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                iterationsCount=cfg.iterations_count,
                reprojectionError=cfg.reprojection_error_px,
                confidence=cfg.confidence,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
        else:
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
    except cv2.error:
        return PnPResult(success=False, method=cfg.method)

    if not success:
        return PnPResult(success=False, method=cfg.method)

    rotation_matrix, _ = cv2.Rodrigues(rvec)
    reprojection_error = reprojection_error_px(object_points, image_points, rvec, tvec, intrinsics)
    if reprojection_error > cfg.max_mean_reprojection_error_px:
        return PnPResult(
            success=False,
            method=cfg.method,
            rvec=np.asarray(rvec, dtype=np.float64).reshape(3),
            tvec=np.asarray(tvec, dtype=np.float64).reshape(3),
            rotation_matrix=np.asarray(rotation_matrix, dtype=np.float64),
            reprojection_error_px=reprojection_error,
            inlier_count=None if inliers is None else int(len(inliers)),
        )
    return PnPResult(
        success=True,
        method=cfg.method,
        rvec=np.asarray(rvec, dtype=np.float64).reshape(3),
        tvec=np.asarray(tvec, dtype=np.float64).reshape(3),
        rotation_matrix=np.asarray(rotation_matrix, dtype=np.float64),
        reprojection_error_px=reprojection_error,
        inlier_count=None if inliers is None else int(len(inliers)),
    )


def project_object_points(
    object_points: NDArray[np.floating],
    rvec: NDArray[np.floating],
    tvec: NDArray[np.floating],
    intrinsics: CameraIntrinsics,
) -> FloatArray:
    projected, _ = cv2.projectPoints(
        np.asarray(object_points, dtype=np.float64),
        np.asarray(rvec, dtype=np.float64).reshape(3, 1),
        np.asarray(tvec, dtype=np.float64).reshape(3, 1),
        intrinsics.camera_matrix,
        intrinsics.dist_coeffs,
    )
    return projected.reshape(-1, 2).astype(np.float64)


def reprojection_error_px(
    object_points: NDArray[np.floating],
    image_points: NDArray[np.floating],
    rvec: NDArray[np.floating],
    tvec: NDArray[np.floating],
    intrinsics: CameraIntrinsics,
) -> float:
    projected = project_object_points(object_points, rvec, tvec, intrinsics)
    image = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(projected - image, axis=1)))


def project_camera_points(points_cv: NDArray[np.floating], intrinsics: CameraIntrinsics) -> FloatArray:
    points = np.asarray(points_cv, dtype=np.float64).reshape(-1, 3)
    z = points[:, 2]
    pixels = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    valid = z > 1e-6
    pixels[valid, 0] = intrinsics.fx_px * points[valid, 0] / z[valid] + intrinsics.cx_px
    pixels[valid, 1] = intrinsics.fy_px * points[valid, 1] / z[valid] + intrinsics.cy_px
    return pixels


def gate_pose_ground_truth_camera(
    gate: GateSpec,
    camera_position_world: FloatArray,
    camera_xmat_world: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return object-to-camera rotation, tvec, and projected 3D corner points in camera frame."""

    center_cv = mujoco_camera_world_to_cv(gate.center_m, camera_position_world, camera_xmat_world).reshape(3)
    right, up, normal = yaw_to_gate_axes(gate.yaw_rad)
    axis_world = np.vstack([gate.center_m + right, gate.center_m + up, gate.center_m + normal])
    axis_cv = mujoco_camera_world_to_cv(axis_world, camera_position_world, camera_xmat_world) - center_cv
    rotation_object_to_camera = axis_cv.T
    corners_world = gate_inner_corners_world(gate)
    corners_cv = mujoco_camera_world_to_cv(corners_world, camera_position_world, camera_xmat_world)
    return rotation_object_to_camera.astype(np.float64), center_cv.astype(np.float64), corners_cv.astype(np.float64)


def rotation_error_deg(rotation_a: FloatArray, rotation_b: FloatArray) -> float:
    rel = np.asarray(rotation_a, dtype=np.float64) @ np.asarray(rotation_b, dtype=np.float64).T
    value = np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(value)))


def rvec_from_rotation(rotation: FloatArray) -> FloatArray:
    rvec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64).reshape(3, 3))
    return rvec.reshape(3)
