"""Shared dataclasses for the figure-8 perception pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _vector3(value: Any, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    return arr


def _optional_array(value: Any, name: str, shape: tuple[int, ...] | None = None) -> FloatArray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


@dataclass(frozen=True)
class GatePose:
    """Gate center and yaw in the world frame.

    World frame convention: x/y are horizontal floor-plane axes and z is up.
    The gate plane is vertical. ``yaw_rad`` defines the gate normal direction
    projected into the x/y plane.
    """

    gate_id: str
    position_m: FloatArray
    yaw_rad: float

    def __post_init__(self) -> None:
        if not self.gate_id:
            raise ValueError("gate_id must be non-empty")
        object.__setattr__(self, "position_m", _vector3(self.position_m, "position_m"))
        object.__setattr__(self, "yaw_rad", float(self.yaw_rad))

    @property
    def normal_vector(self) -> FloatArray:
        return np.array([np.cos(self.yaw_rad), np.sin(self.yaw_rad), 0.0], dtype=np.float64)

    @property
    def right_vector(self) -> FloatArray:
        return np.array([-np.sin(self.yaw_rad), np.cos(self.yaw_rad), 0.0], dtype=np.float64)

    @property
    def up_vector(self) -> FloatArray:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)


@dataclass(frozen=True)
class GateSpec:
    """Physical square gate frame specification."""

    pose: GatePose
    outer_side_m: float = 2.7
    inner_side_m: float = 1.5
    beam_depth_m: float = 0.18
    color_rgb: tuple[int, int, int] = (255, 80, 40)

    def __post_init__(self) -> None:
        if self.outer_side_m <= 0.0:
            raise ValueError("outer_side_m must be positive")
        if self.inner_side_m <= 0.0:
            raise ValueError("inner_side_m must be positive")
        if self.outer_side_m <= self.inner_side_m:
            raise ValueError("outer_side_m must be greater than inner_side_m")
        if self.beam_depth_m <= 0.0:
            raise ValueError("beam_depth_m must be positive")
        if len(self.color_rgb) != 3 or any(channel < 0 or channel > 255 for channel in self.color_rgb):
            raise ValueError("color_rgb must contain three 0-255 channels")

    @property
    def gate_id(self) -> str:
        return self.pose.gate_id

    @property
    def center_m(self) -> FloatArray:
        return self.pose.position_m

    @property
    def yaw_rad(self) -> float:
        return self.pose.yaw_rad

    @property
    def frame_thickness_m(self) -> float:
        return (self.outer_side_m - self.inner_side_m) / 2.0


@dataclass(frozen=True)
class CourseSpec:
    """Collection of static gates and the course-level parameters that made them."""

    name: str
    gates: tuple[GateSpec, ...]
    altitude_m: float
    x_radius_m: float
    y_radius_m: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        if not self.gates:
            raise ValueError("CourseSpec requires at least one gate")
        object.__setattr__(self, "gates", tuple(self.gates))
        object.__setattr__(self, "altitude_m", float(self.altitude_m))
        object.__setattr__(self, "x_radius_m", float(self.x_radius_m))
        object.__setattr__(self, "y_radius_m", float(self.y_radius_m))


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics and OpenCV distortion coefficients."""

    width_px: int
    height_px: int
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    dist_coeffs: FloatArray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))

    def __post_init__(self) -> None:
        if self.width_px <= 0 or self.height_px <= 0:
            raise ValueError("camera image dimensions must be positive")
        if self.fx_px <= 0.0 or self.fy_px <= 0.0:
            raise ValueError("focal lengths must be positive")
        object.__setattr__(self, "dist_coeffs", np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1))

    @property
    def camera_matrix(self) -> FloatArray:
        return np.array(
            [
                [self.fx_px, 0.0, self.cx_px],
                [0.0, self.fy_px, self.cy_px],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class CameraPose:
    """Scripted camera pose in the world frame."""

    timestamp_s: float
    position_m: FloatArray
    yaw_rad: float
    pitch_rad: float = 0.0
    roll_rad: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_s", float(self.timestamp_s))
        object.__setattr__(self, "position_m", _vector3(self.position_m, "position_m"))
        object.__setattr__(self, "yaw_rad", float(self.yaw_rad))
        object.__setattr__(self, "pitch_rad", float(self.pitch_rad))
        object.__setattr__(self, "roll_rad", float(self.roll_rad))

    @property
    def forward_vector(self) -> FloatArray:
        return np.array([np.cos(self.yaw_rad), np.sin(self.yaw_rad), 0.0], dtype=np.float64)


@dataclass(frozen=True)
class TrajectorySample:
    """One timestamped sample along the scripted figure-8 camera path."""

    frame_index: int
    timestamp_s: float
    pose: CameraPose
    tangent_world: FloatArray
    progress: float
    lap_index: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_index", int(self.frame_index))
        object.__setattr__(self, "timestamp_s", float(self.timestamp_s))
        tangent = _vector3(self.tangent_world, "tangent_world")
        norm = float(np.linalg.norm(tangent))
        if norm == 0.0:
            raise ValueError("tangent_world must be non-zero")
        object.__setattr__(self, "tangent_world", tangent / norm)
        object.__setattr__(self, "progress", float(self.progress))
        object.__setattr__(self, "lap_index", int(self.lap_index))


@dataclass(frozen=True)
class FrameRecord:
    frame_index: int
    timestamp_s: float
    camera_pose: CameraPose
    target_gate_id: str
    rgb_path: Path | None = None
    gt_gate_pose_camera: FloatArray | None = None
    visible_gate_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "gt_gate_pose_camera", _optional_array(self.gt_gate_pose_camera, "gt_gate_pose_camera"))
        object.__setattr__(self, "visible_gate_ids", tuple(self.visible_gate_ids))


@dataclass(frozen=True)
class DetectionResult:
    frame_index: int
    success: bool
    confidence: float
    mask_area_px: int
    candidate_count: int
    corners_px: FloatArray | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "corners_px", _optional_array(self.corners_px, "corners_px", (4, 2)))


@dataclass(frozen=True)
class PnPResult:
    success: bool
    method: str
    rvec: FloatArray | None = None
    tvec: FloatArray | None = None
    rotation_matrix: FloatArray | None = None
    reprojection_error_px: float | None = None
    inlier_count: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rvec", _optional_array(self.rvec, "rvec"))
        object.__setattr__(self, "tvec", _optional_array(self.tvec, "tvec"))
        object.__setattr__(self, "rotation_matrix", _optional_array(self.rotation_matrix, "rotation_matrix", (3, 3)))


@dataclass(frozen=True)
class RunMetrics:
    frame_count: int
    detection_rate: float
    stable_pose_rate: float
    mean_reprojection_error_px: float | None
    mean_translation_error_m: float | None
    mean_rotation_error_deg: float | None
    longest_detection_span_frames: int
    by_segment_type: dict[str, dict[str, float]] = field(default_factory=dict)
