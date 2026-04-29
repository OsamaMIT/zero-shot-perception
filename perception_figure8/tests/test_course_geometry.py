import numpy as np

from perception_figure8.course import (
    Figure8CourseConfig,
    gate_beam_boxes,
    gate_inner_corners_local,
    gate_inner_corners_world,
    generate_figure8_course,
)


def test_gate_inner_corners_use_inner_opening_side() -> None:
    corners = gate_inner_corners_local(1.5)

    assert corners.shape == (4, 3)
    assert np.allclose(corners[:, 2], 0.0)
    side_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    assert np.allclose(side_lengths, 1.5)


def test_default_course_has_six_same_altitude_gates() -> None:
    course = generate_figure8_course()

    assert course.name == "easy_figure8"
    assert len(course.gates) == 6
    assert np.isclose(course.x_radius_m, 10.0)
    assert np.isclose(course.y_radius_m, 5.0)
    assert all(np.isclose(gate.center_m[2], 1.5) for gate in course.gates)
    assert len({gate.gate_id for gate in course.gates}) == 6


def test_default_course_has_wide_gate_spacing() -> None:
    course = generate_figure8_course()
    centers = np.vstack([gate.center_m for gate in course.gates])
    closed_centers = np.vstack([centers, centers[0]])
    adjacent_distances = np.linalg.norm(np.diff(closed_centers, axis=0), axis=1)
    pairwise = np.linalg.norm(centers[:, None, :2] - centers[None, :, :2], axis=-1)
    pairwise[pairwise == 0.0] = np.inf

    assert adjacent_distances.min() > 8.0
    assert pairwise.min() > 4.5


def test_default_course_uses_symmetric_constant_radius_loops() -> None:
    course = generate_figure8_course()

    assert course.metadata["path"] == "symmetric_tangent_circles_figure8"
    assert np.isclose(course.metadata["loop_radius_m"], 5.0)
    assert np.allclose(course.metadata["loop_centers_xy"], [[5.0, 0.0], [-5.0, 0.0]])


def test_gate_yaw_is_aligned_to_course_tangent() -> None:
    course = generate_figure8_course()

    for gate, tangent in zip(course.gates, course.metadata["gate_tangent_vectors"], strict=True):
        normal = gate.pose.normal_vector
        assert np.dot(normal[:2], np.asarray(tangent)[:2]) > 0.999


def test_world_corners_remain_square_at_gate_pose() -> None:
    course = generate_figure8_course(Figure8CourseConfig(gate_count=1))
    gate = course.gates[0]
    corners = gate_inner_corners_world(gate)

    assert corners.shape == (4, 3)
    side_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    assert np.allclose(side_lengths, gate.inner_side_m)
    assert np.allclose(corners[:, 2].max() - corners[:, 2].min(), gate.inner_side_m)


def test_gate_beams_match_required_frame_thickness() -> None:
    gate = generate_figure8_course(Figure8CourseConfig(gate_count=1)).gates[0]
    beams = gate_beam_boxes(gate)

    assert len(beams) == 4
    assert np.isclose(gate.frame_thickness_m, 0.6)
    sizes = {beam.name.split("_")[-1]: beam.size_m for beam in beams}
    assert np.allclose(sizes["top"], [2.7, 0.6, gate.beam_depth_m])
    assert np.allclose(sizes["bottom"], [2.7, 0.6, gate.beam_depth_m])
    assert np.allclose(sizes["left"], [0.6, 1.5, gate.beam_depth_m])
    assert np.allclose(sizes["right"], [0.6, 1.5, gate.beam_depth_m])
