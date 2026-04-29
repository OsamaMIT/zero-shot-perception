import numpy as np
import pytest

from perception_figure8.trajectory import Figure8TrajectoryConfig, sample_figure8_trajectory


def test_trajectory_returns_requested_sample_count() -> None:
    samples = sample_figure8_trajectory(Figure8TrajectoryConfig(sample_count=25, laps=2))

    assert len(samples) == 25
    assert samples[0].frame_index == 0
    assert samples[-1].frame_index == 24
    assert samples[-1].lap_index == 1


def test_trajectory_has_level_motion_and_monotonic_time() -> None:
    samples = sample_figure8_trajectory(Figure8TrajectoryConfig(sample_count=50))
    timestamps = np.array([sample.timestamp_s for sample in samples])
    altitudes = np.array([sample.pose.position_m[2] for sample in samples])
    pitch = np.array([sample.pose.pitch_rad for sample in samples])
    roll = np.array([sample.pose.roll_rad for sample in samples])

    assert np.all(np.diff(timestamps) > 0.0)
    assert np.allclose(altitudes, 1.5)
    assert np.allclose(pitch, 0.0)
    assert np.allclose(roll, 0.0)


def test_trajectory_heading_matches_tangent() -> None:
    samples = sample_figure8_trajectory(Figure8TrajectoryConfig(sample_count=40))

    for sample in samples:
        assert np.dot(sample.pose.forward_vector[:2], sample.tangent_world[:2]) > 0.999


def test_trajectory_samples_are_approximately_constant_speed() -> None:
    cfg = Figure8TrajectoryConfig(sample_count=160, speed_mps=0.8)
    samples = sample_figure8_trajectory(cfg)
    positions = np.vstack([sample.pose.position_m for sample in samples])
    timestamps = np.array([sample.timestamp_s for sample in samples])

    segment_distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    segment_durations = np.diff(timestamps)
    speeds = segment_distances / segment_durations

    assert np.median(speeds) == pytest.approx(cfg.speed_mps, rel=0.04)
    assert np.percentile(np.abs(speeds - cfg.speed_mps), 95) < 0.08


def test_trajectory_is_rounded_two_lobe_figure8() -> None:
    samples = sample_figure8_trajectory(Figure8TrajectoryConfig(sample_count=240))
    positions = np.vstack([sample.pose.position_m for sample in samples])
    tangents = np.vstack([sample.tangent_world for sample in samples])

    assert positions[:, 0].min() < -9.8
    assert positions[:, 0].max() > 9.8
    assert positions[:, 1].min() < -4.8
    assert positions[:, 1].max() > 4.8
    center_passes = np.sum(np.linalg.norm(positions[:, :2], axis=1) < 0.35)
    assert center_passes >= 2

    tangent_alignment = np.sum(tangents[:-1] * tangents[1:], axis=1)
    assert np.percentile(tangent_alignment, 5) > 0.95


def test_trajectory_lobes_have_constant_circle_radius() -> None:
    samples = sample_figure8_trajectory(Figure8TrajectoryConfig(sample_count=360))
    positions = np.vstack([sample.pose.position_m for sample in samples])
    loop_radius = 5.0
    right_center = np.array([loop_radius, 0.0])
    left_center = np.array([-loop_radius, 0.0])
    centers = np.where(positions[:, :1] >= 0.0, right_center, left_center)
    radii = np.linalg.norm(positions[:, :2] - centers, axis=1)

    assert np.max(np.abs(radii - loop_radius)) < 1e-9
