"""Run directory management and ground-truth target selection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from perception_figure8.geometry import polygon_area
from perception_figure8.pnp import gate_pose_ground_truth_camera, project_camera_points
from perception_figure8.sim import RenderedFrame
from perception_figure8.types import CameraIntrinsics, CourseSpec, GateSpec

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RunDirectories:
    root: Path
    rgb: Path
    masks: Path
    overlays: Path
    debug: Path
    state: Path
    plots: Path
    logs: Path


@dataclass(frozen=True)
class TargetGateTruth:
    gate: GateSpec
    visible_gate_ids: tuple[str, ...]
    gt_rotation: FloatArray
    gt_tvec: FloatArray
    gt_corners_camera: FloatArray
    gt_corners_px: FloatArray


def create_run_directories(root: str | Path) -> RunDirectories:
    root_path = Path(root).expanduser()
    if not root_path.is_absolute():
        root_path = Path.cwd() / root_path
    timestamped = root_path / datetime.now().strftime("%Y%m%d_%H%M%S")
    dirs = RunDirectories(
        root=timestamped,
        rgb=timestamped / "rgb",
        masks=timestamped / "masks",
        overlays=timestamped / "overlays",
        debug=timestamped / "debug_panels",
        state=timestamped / "state_views",
        plots=timestamped / "plots",
        logs=timestamped / "logs",
    )
    for path in dirs.__dict__.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return dirs


def save_rgb(path: str | Path, rgb: NDArray[np.uint8]) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def save_gray(path: str | Path, mask: NDArray[np.uint8]) -> None:
    cv2.imwrite(str(path), mask)


def select_target_gate(
    course: CourseSpec,
    frame: RenderedFrame,
    intrinsics: CameraIntrinsics,
    *,
    min_depth_m: float = 0.20,
) -> TargetGateTruth:
    scored: list[tuple[float, GateSpec, FloatArray, FloatArray, FloatArray, FloatArray]] = []
    visible: list[str] = []

    for gate in course.gates:
        gt_rotation, gt_tvec, corners_cv = gate_pose_ground_truth_camera(
            gate,
            frame.camera_position_world,
            frame.camera_xmat_world,
        )
        corners_px = project_camera_points(corners_cv, intrinsics)
        in_front = bool(np.all(corners_cv[:, 2] > min_depth_m) and gt_tvec[2] > min_depth_m)
        finite = bool(np.all(np.isfinite(corners_px)))
        if not in_front or not finite:
            continue
        width = intrinsics.width_px
        height = intrinsics.height_px
        margin = 160.0
        overlaps_image = bool(
            np.any((corners_px[:, 0] >= -margin) & (corners_px[:, 0] <= width + margin))
            and np.any((corners_px[:, 1] >= -margin) & (corners_px[:, 1] <= height + margin))
        )
        if overlaps_image:
            visible.append(gate.gate_id)
        area = polygon_area(corners_px)
        if area <= 20.0:
            continue
        score = area / max(1.0, gt_tvec[2])
        if overlaps_image:
            score *= 2.0
        scored.append((score, gate, gt_rotation, gt_tvec, corners_cv, corners_px))

    if not scored:
        fallback: list[tuple[float, GateSpec, FloatArray, FloatArray, FloatArray, FloatArray]] = []
        for gate in course.gates:
            gt_rotation, gt_tvec, corners_cv = gate_pose_ground_truth_camera(
                gate,
                frame.camera_position_world,
                frame.camera_xmat_world,
            )
            corners_px = project_camera_points(corners_cv, intrinsics)
            if gt_tvec[2] > min_depth_m:
                fallback.append((-gt_tvec[2], gate, gt_rotation, gt_tvec, corners_cv, corners_px))
        if not fallback:
            raise RuntimeError("No gate is in front of the camera")
        scored = fallback

    scored.sort(key=lambda item: item[0], reverse=True)
    _, gate, gt_rotation, gt_tvec, corners_cv, corners_px = scored[0]
    return TargetGateTruth(
        gate=gate,
        visible_gate_ids=tuple(visible),
        gt_rotation=gt_rotation,
        gt_tvec=gt_tvec,
        gt_corners_camera=corners_cv,
        gt_corners_px=corners_px,
    )


def select_target_gate_matching_corners(
    course: CourseSpec,
    frame: RenderedFrame,
    intrinsics: CameraIntrinsics,
    detected_corners_px: FloatArray,
    *,
    min_depth_m: float = 0.20,
) -> TargetGateTruth:
    """Choose the visible gate whose projected opening best matches a detected quad."""

    detected = np.asarray(detected_corners_px, dtype=np.float64).reshape(4, 2)
    detected_center = detected.mean(axis=0)
    detected_area = max(1.0, polygon_area(detected))
    scored: list[tuple[float, GateSpec, FloatArray, FloatArray, FloatArray, FloatArray]] = []
    visible: list[str] = []

    for gate in course.gates:
        gt_rotation, gt_tvec, corners_cv = gate_pose_ground_truth_camera(
            gate,
            frame.camera_position_world,
            frame.camera_xmat_world,
        )
        if not (np.all(corners_cv[:, 2] > min_depth_m) and gt_tvec[2] > min_depth_m):
            continue
        corners_px = project_camera_points(corners_cv, intrinsics)
        if not np.all(np.isfinite(corners_px)):
            continue
        width = intrinsics.width_px
        height = intrinsics.height_px
        margin = 160.0
        overlaps_image = bool(
            np.any((corners_px[:, 0] >= -margin) & (corners_px[:, 0] <= width + margin))
            and np.any((corners_px[:, 1] >= -margin) & (corners_px[:, 1] <= height + margin))
        )
        if not overlaps_image:
            continue
        visible.append(gate.gate_id)
        projected_center = corners_px.mean(axis=0)
        projected_area = max(1.0, polygon_area(corners_px))
        center_error = float(np.linalg.norm(projected_center - detected_center))
        area_error = abs(np.log(projected_area / detected_area))
        score = center_error + 80.0 * area_error
        scored.append((score, gate, gt_rotation, gt_tvec, corners_cv, corners_px))

    if not scored:
        return select_target_gate(course, frame, intrinsics, min_depth_m=min_depth_m)

    scored.sort(key=lambda item: item[0])
    _, gate, gt_rotation, gt_tvec, corners_cv, corners_px = scored[0]
    return TargetGateTruth(
        gate=gate,
        visible_gate_ids=tuple(visible),
        gt_rotation=gt_rotation,
        gt_tvec=gt_tvec,
        gt_corners_camera=corners_cv,
        gt_corners_px=corners_px,
    )


def record_to_jsonable(record: dict[str, Any]) -> dict[str, Any]:
    jsonable: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, np.ndarray):
            jsonable[key] = value.tolist()
        elif isinstance(value, np.generic):
            jsonable[key] = value.item()
        elif isinstance(value, Path):
            jsonable[key] = str(value)
        else:
            jsonable[key] = value
    return jsonable
