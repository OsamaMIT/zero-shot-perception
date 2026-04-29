"""Metric computation for per-frame and run-level perception quality."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from perception_figure8.pnp import rotation_error_deg
from perception_figure8.types import PnPResult, RunMetrics


@dataclass(frozen=True)
class FrameMetrics:
    frame_index: int
    timestamp_s: float
    target_gate_id: str
    detection_success: bool
    pose_success: bool
    candidate_confidence: float
    segmentation_area_px: int
    reprojection_error_px: float | None
    estimated_distance_m: float | None
    ground_truth_distance_m: float
    translation_error_m: float | None
    rotation_error_deg: float | None
    segment_type: str

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def classify_segment(progress: float, distance_to_gate_m: float) -> str:
    if distance_to_gate_m < 1.2:
        return "near_gate_passage"
    phase = (progress % 0.25) / 0.25
    if 0.35 <= phase <= 0.65:
        return "straightish"
    if phase > 0.80:
        return "post_gate_exit"
    return "curved"


def compute_frame_metrics(
    *,
    frame_index: int,
    timestamp_s: float,
    target_gate_id: str,
    detection_success: bool,
    candidate_confidence: float,
    segmentation_area_px: int,
    pnp_result: PnPResult,
    gt_tvec: np.ndarray,
    gt_rotation: np.ndarray,
    progress: float,
) -> FrameMetrics:
    pose_success = bool(pnp_result.success and pnp_result.tvec is not None and pnp_result.rotation_matrix is not None)
    gt_distance = float(np.linalg.norm(gt_tvec))
    translation_error = None
    rotation_error = None
    estimated_distance = None
    if pose_success and pnp_result.tvec is not None and pnp_result.rotation_matrix is not None:
        translation_error = float(np.linalg.norm(pnp_result.tvec - gt_tvec))
        # The gate is a planar, visually two-sided square frame. When the camera
        # sees the back side, solvePnP can return the equivalent frame with local
        # x/z axes flipped while preserving the same projected corners. Report the
        # lower of those two physically equivalent orientation errors.
        backside_equivalent = gt_rotation @ np.diag([-1.0, 1.0, -1.0])
        rotation_error = min(
            rotation_error_deg(pnp_result.rotation_matrix, gt_rotation),
            rotation_error_deg(pnp_result.rotation_matrix, backside_equivalent),
        )
        estimated_distance = float(np.linalg.norm(pnp_result.tvec))
    return FrameMetrics(
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        target_gate_id=target_gate_id,
        detection_success=detection_success,
        pose_success=pose_success,
        candidate_confidence=float(candidate_confidence),
        segmentation_area_px=int(segmentation_area_px),
        reprojection_error_px=pnp_result.reprojection_error_px if pose_success else None,
        estimated_distance_m=estimated_distance,
        ground_truth_distance_m=gt_distance,
        translation_error_m=translation_error,
        rotation_error_deg=rotation_error,
        segment_type=classify_segment(progress, gt_distance),
    )


def _mean(values: list[float]) -> float | None:
    clean = [float(value) for value in values if np.isfinite(value)]
    return None if not clean else float(np.mean(clean))


def longest_success_span(metrics: list[FrameMetrics]) -> int:
    best = 0
    current = 0
    for metric in metrics:
        if metric.pose_success:
            current += 1
        else:
            best = max(best, current)
            current = 0
    return max(best, current)


def aggregate_metrics(metrics: list[FrameMetrics]) -> RunMetrics:
    if not metrics:
        return RunMetrics(0, 0.0, 0.0, None, None, None, 0, {})
    frame_count = len(metrics)
    detection_rate = sum(metric.detection_success for metric in metrics) / frame_count
    stable_pose_rate = sum(metric.pose_success for metric in metrics) / frame_count
    by_segment: dict[str, dict[str, float]] = {}
    for segment in sorted({metric.segment_type for metric in metrics}):
        subset = [metric for metric in metrics if metric.segment_type == segment]
        by_segment[segment] = {
            "frame_count": float(len(subset)),
            "detection_rate": float(sum(metric.detection_success for metric in subset) / len(subset)),
            "pose_success_rate": float(sum(metric.pose_success for metric in subset) / len(subset)),
        }
    return RunMetrics(
        frame_count=frame_count,
        detection_rate=float(detection_rate),
        stable_pose_rate=float(stable_pose_rate),
        mean_reprojection_error_px=_mean([m.reprojection_error_px for m in metrics if m.reprojection_error_px is not None]),
        mean_translation_error_m=_mean([m.translation_error_m for m in metrics if m.translation_error_m is not None]),
        mean_rotation_error_deg=_mean([m.rotation_error_deg for m in metrics if m.rotation_error_deg is not None]),
        longest_detection_span_frames=longest_success_span(metrics),
        by_segment_type=by_segment,
    )
