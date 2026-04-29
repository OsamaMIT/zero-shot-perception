import cv2
import numpy as np
import pytest

from perception_figure8.course import Figure8CourseConfig, generate_figure8_course
from perception_figure8.geometry import extract_quad_candidates, order_corners_tl_tr_br_bl, validate_quad
from perception_figure8.metrics import aggregate_metrics, compute_frame_metrics
from perception_figure8.pnp import PnPConfig, gate_object_points, project_object_points, solve_gate_pnp
from perception_figure8.segmentation import ColorRange, SegmentationConfig, segment_gate_color
from perception_figure8.types import CameraIntrinsics, PnPResult


def test_corner_ordering_is_top_left_clockwise() -> None:
    points = np.array([[80, 70], [20, 20], [80, 20], [20, 70]], dtype=np.float64)
    ordered = order_corners_tl_tr_br_bl(points)

    assert np.allclose(ordered, [[20, 20], [80, 20], [80, 70], [20, 70]])


def test_validate_quad_accepts_rectangular_convex_quad() -> None:
    quad = np.array([[20, 20], [100, 22], [98, 95], [18, 92]], dtype=np.float64)
    ok, area, aspect, rectangularity = validate_quad(quad)

    assert ok
    assert area > 5000
    assert aspect < 1.2
    assert rectangularity > 0.9


def test_segmentation_and_quad_extraction_on_synthetic_gate() -> None:
    rgb = np.zeros((180, 240, 3), dtype=np.uint8)
    cv2.rectangle(rgb, (50, 30), (190, 170), (255, 80, 40), thickness=-1)
    cv2.rectangle(rgb, (86, 66), (154, 134), (0, 0, 0), thickness=-1)
    config = SegmentationConfig(
        color_space="hsv",
        ranges=(ColorRange((0, 60, 50), (25, 255, 255)),),
        open_kernel_px=1,
        close_kernel_px=1,
        min_area_px=50,
    )

    segmentation = segment_gate_color(rgb, config)
    candidates = extract_quad_candidates(segmentation.clean_mask)

    assert segmentation.mask_area_px > 0
    assert candidates
    assert candidates[0].source == "inner_hole"
    assert candidates[0].confidence > 0.5


def test_pnp_solve_returns_pose_and_low_reprojection_error() -> None:
    gate = generate_figure8_course(Figure8CourseConfig(gate_count=1)).gates[0]
    intrinsics = CameraIntrinsics(640, 480, 420.0, 420.0, 320.0, 240.0)
    object_points = gate_object_points(gate)
    rvec = np.array([0.03, -0.04, 0.02], dtype=np.float64)
    tvec = np.array([0.1, -0.05, 3.0], dtype=np.float64)
    image_points = project_object_points(object_points, rvec, tvec, intrinsics)

    result = solve_gate_pnp(
        image_points,
        gate,
        intrinsics,
        PnPConfig(method="solvePnP", max_mean_reprojection_error_px=1.0),
    )

    assert result.success
    assert result.rvec is not None and result.rvec.shape == (3,)
    assert result.tvec is not None and result.tvec.shape == (3,)
    assert result.rotation_matrix is not None and result.rotation_matrix.shape == (3, 3)
    assert result.reprojection_error_px == pytest.approx(0.0, abs=1e-6)


def test_metric_aggregation_counts_success_spans() -> None:
    gt_tvec = np.array([0.0, 0.0, 3.0])
    gt_rotation = np.eye(3)
    success = PnPResult(
        success=True,
        method="test",
        rvec=np.zeros(3),
        tvec=np.array([0.1, 0.0, 3.0]),
        rotation_matrix=np.eye(3),
        reprojection_error_px=0.5,
    )
    failure = PnPResult(success=False, method="test")
    metrics = [
        compute_frame_metrics(
            frame_index=0,
            timestamp_s=0.0,
            target_gate_id="gate",
            detection_success=True,
            candidate_confidence=0.9,
            segmentation_area_px=100,
            pnp_result=success,
            gt_tvec=gt_tvec,
            gt_rotation=gt_rotation,
            progress=0.1,
        ),
        compute_frame_metrics(
            frame_index=1,
            timestamp_s=1.0,
            target_gate_id="gate",
            detection_success=False,
            candidate_confidence=0.0,
            segmentation_area_px=0,
            pnp_result=failure,
            gt_tvec=gt_tvec,
            gt_rotation=gt_rotation,
            progress=0.2,
        ),
    ]

    summary = aggregate_metrics(metrics)
    assert summary.frame_count == 2
    assert summary.detection_rate == 0.5
    assert summary.stable_pose_rate == 0.5
    assert summary.longest_detection_span_frames == 1
