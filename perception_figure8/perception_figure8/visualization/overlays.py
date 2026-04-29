"""Debug overlays, two live-view panels, plots, and video helpers."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from perception_figure8.geometry import QuadCandidate
from perception_figure8.metrics import FrameMetrics
from perception_figure8.pnp import gate_object_points, project_object_points
from perception_figure8.types import CameraIntrinsics, CourseSpec, GateSpec, PnPResult, TrajectorySample
from perception_figure8.utils.transforms import cv_to_mujoco_camera_world

FloatArray = NDArray[np.float64]


def _draw_polyline(image: NDArray[np.uint8], points: FloatArray, color: tuple[int, int, int], thickness: int = 2) -> None:
    if not np.all(np.isfinite(points)):
        return
    pts = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], True, color, thickness, cv2.LINE_AA)


def _label(image: NDArray[np.uint8], text: str, origin: tuple[int, int]) -> None:
    x, y = origin
    (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(image, (x - 4, y - h - 5), (x + w + 4, y + baseline + 4), (25, 25, 25), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def draw_camera_overlay(
    rgb: NDArray[np.uint8],
    candidate: QuadCandidate | None,
    pnp_result: PnPResult,
    gt_corners_px: FloatArray,
    gate: GateSpec,
    intrinsics: CameraIntrinsics,
) -> NDArray[np.uint8]:
    overlay = rgb.copy()
    if candidate is not None:
        cv2.drawContours(overlay, [candidate.contour], -1, (0, 255, 0), 2)
        _draw_polyline(overlay, candidate.corners_px, (255, 220, 0), 2)
        for idx, point in enumerate(candidate.corners_px):
            p = tuple(np.round(point).astype(int))
            cv2.circle(overlay, p, 4, (255, 220, 0), -1, cv2.LINE_AA)
            cv2.putText(overlay, str(idx), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)

    if pnp_result.success and pnp_result.rvec is not None and pnp_result.tvec is not None:
        projected = project_object_points(gate_object_points(gate), pnp_result.rvec, pnp_result.tvec, intrinsics)
        _draw_polyline(overlay, projected, (255, 0, 255), 2)

    _draw_polyline(overlay, gt_corners_px, (0, 220, 255), 2)
    _label(overlay, "detected corners: yellow", (10, 22))
    _label(overlay, "PnP reproj: magenta  GT: cyan", (10, 48))
    return overlay


def make_camera_debug_panel(
    rgb: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    candidate: QuadCandidate | None,
    pnp_result: PnPResult,
    gt_corners_px: FloatArray,
    gate: GateSpec,
    intrinsics: CameraIntrinsics,
) -> NDArray[np.uint8]:
    overlay = draw_camera_overlay(rgb, candidate, pnp_result, gt_corners_px, gate, intrinsics)
    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    mask_rgb[:, :, 0] = np.maximum(mask_rgb[:, :, 0], mask)
    mask_rgb[:, :, 1] = np.maximum(mask_rgb[:, :, 1], mask // 3)
    _label(mask_rgb, "initial color segmentation mask", (10, 24))
    return np.hstack([overlay, mask_rgb])


def _world_to_canvas(point_xy: FloatArray, bounds: tuple[float, float, float, float], size: tuple[int, int]) -> tuple[int, int]:
    min_x, max_x, min_y, max_y = bounds
    width, height = size
    x = int((point_xy[0] - min_x) / max(1e-6, max_x - min_x) * (width - 1))
    y = int((1.0 - (point_xy[1] - min_y) / max(1e-6, max_y - min_y)) * (height - 1))
    return x, y


def _course_bounds(course: CourseSpec, trajectory: tuple[TrajectorySample, ...]) -> tuple[float, float, float, float]:
    gate_positions = np.vstack([gate.center_m[:2] for gate in course.gates])
    trajectory_positions = np.vstack([sample.pose.position_m[:2] for sample in trajectory])
    points = np.vstack([gate_positions, trajectory_positions])
    pad = 1.5
    return (
        float(points[:, 0].min() - pad),
        float(points[:, 0].max() + pad),
        float(points[:, 1].min() - pad),
        float(points[:, 1].max() + pad),
    )


def make_state_view(
    *,
    course: CourseSpec,
    trajectory: tuple[TrajectorySample, ...],
    current_sample: TrajectorySample,
    target_gate: GateSpec,
    camera_position_world: FloatArray,
    camera_xmat_world: FloatArray,
    pnp_result: PnPResult,
    gt_tvec: FloatArray,
    metric: FrameMetrics,
    width: int = 980,
    height: int = 520,
) -> NDArray[np.uint8]:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    plot_width = int(width * 0.56)
    plot_height = height
    bounds = _course_bounds(course, trajectory)

    path_points = [_world_to_canvas(sample.pose.position_m[:2], bounds, (plot_width, plot_height)) for sample in trajectory]
    if len(path_points) > 1:
        cv2.polylines(canvas, [np.asarray(path_points, dtype=np.int32)], False, (80, 80, 80), 2, cv2.LINE_AA)

    for gate in course.gates:
        center = _world_to_canvas(gate.center_m[:2], bounds, (plot_width, plot_height))
        color = (255, 120, 20) if gate.gate_id == target_gate.gate_id else (120, 120, 120)
        cv2.circle(canvas, center, 6, color, -1, cv2.LINE_AA)
        normal_end_world = gate.center_m[:2] + gate.pose.normal_vector[:2] * 0.55
        end = _world_to_canvas(normal_end_world, bounds, (plot_width, plot_height))
        cv2.line(canvas, center, end, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, gate.gate_id[-2:], (center[0] + 7, center[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cam = _world_to_canvas(camera_position_world[:2], bounds, (plot_width, plot_height))
    cv2.circle(canvas, cam, 7, (20, 90, 255), -1, cv2.LINE_AA)
    forward_world = cv_to_mujoco_camera_world(np.array([0.0, 0.0, 1.0]), camera_position_world, camera_xmat_world)
    forward_xy = forward_world[:2] - camera_position_world[:2]
    if np.linalg.norm(forward_xy) > 1e-6:
        forward_xy = forward_xy / np.linalg.norm(forward_xy)
        end = _world_to_canvas(camera_position_world[:2] + forward_xy * 0.8, bounds, (plot_width, plot_height))
        cv2.line(canvas, cam, end, (20, 90, 255), 2, cv2.LINE_AA)

    if pnp_result.success and pnp_result.tvec is not None:
        estimated_gate_world = cv_to_mujoco_camera_world(pnp_result.tvec, camera_position_world, camera_xmat_world)
        est = _world_to_canvas(estimated_gate_world[:2], bounds, (plot_width, plot_height))
        cv2.circle(canvas, est, 7, (220, 30, 220), 2, cv2.LINE_AA)
        cv2.line(canvas, cam, est, (220, 30, 220), 1, cv2.LINE_AA)

    divider_x = plot_width + 8
    cv2.line(canvas, (divider_x, 0), (divider_x, height), (190, 190, 190), 1)
    x = divider_x + 18
    y = 34
    lines = [
        "PnP State vs GT",
        f"frame: {metric.frame_index}",
        f"target: {target_gate.gate_id}",
        f"detected: {metric.detection_success}",
        f"pose valid: {metric.pose_success}",
        f"confidence: {metric.candidate_confidence:.2f}",
        f"GT dist: {metric.ground_truth_distance_m:.2f} m",
        f"PnP dist: {metric.estimated_distance_m:.2f} m" if metric.estimated_distance_m is not None else "PnP dist: n/a",
        f"trans err: {metric.translation_error_m:.3f} m" if metric.translation_error_m is not None else "trans err: n/a",
        f"rot err: {metric.rotation_error_deg:.1f} deg" if metric.rotation_error_deg is not None else "rot err: n/a",
        f"reproj: {metric.reprojection_error_px:.2f} px" if metric.reprojection_error_px is not None else "reproj: n/a",
        f"GT t: [{gt_tvec[0]:.2f}, {gt_tvec[1]:.2f}, {gt_tvec[2]:.2f}]",
    ]
    if pnp_result.success and pnp_result.tvec is not None:
        lines.append(f"PnP t: [{pnp_result.tvec[0]:.2f}, {pnp_result.tvec[1]:.2f}, {pnp_result.tvec[2]:.2f}]")
    for idx, line in enumerate(lines):
        color = (35, 35, 35) if idx != 0 else (0, 0, 0)
        scale = 0.52 if idx != 0 else 0.62
        thickness = 2 if idx == 0 else 1
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        y += 31 if idx == 0 else 28
    return canvas


def save_error_plots(metrics: list[FrameMetrics], output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not metrics:
        return
    frames = np.asarray([metric.frame_index for metric in metrics])
    distances = np.asarray([metric.ground_truth_distance_m for metric in metrics])
    translation = np.asarray([np.nan if metric.translation_error_m is None else metric.translation_error_m for metric in metrics])
    rotation = np.asarray([np.nan if metric.rotation_error_deg is None else metric.rotation_error_deg for metric in metrics])
    reprojection = np.asarray([np.nan if metric.reprojection_error_px is None else metric.reprojection_error_px for metric in metrics])

    plt.figure(figsize=(9, 5))
    plt.plot(frames, translation, label="translation error m")
    plt.plot(frames, rotation, label="rotation error deg")
    plt.plot(frames, reprojection, label="reprojection error px")
    plt.xlabel("frame")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "error_vs_frame.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(distances, translation, s=16, label="translation error m")
    plt.scatter(distances, reprojection, s=16, label="reprojection error px")
    plt.xlabel("ground-truth distance to target gate m")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "error_vs_distance.png", dpi=150)
    plt.close()


def write_video(frames_rgb: list[NDArray[np.uint8]], path: str | Path, fps: float) -> None:
    if not frames_rgb:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames_rgb:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
