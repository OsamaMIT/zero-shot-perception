"""Slow constant-speed figure-8 camera trajectory sampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from perception_figure8.course.figure8 import figure8_position, figure8_tangent
from perception_figure8.types import CameraPose, TrajectorySample
from perception_figure8.utils.transforms import normalize_vector, yaw_from_tangent

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Figure8TrajectoryConfig:
    x_radius_m: float = 10.0
    y_radius_m: float = 5.0
    altitude_m: float = 1.5
    speed_mps: float = 0.8
    sample_count: int = 240
    laps: int = 1
    start_phase_rad: float = 0.0
    lookahead_distance_m: float = 0.0
    dense_samples_per_lap: int = 4096

    def __post_init__(self) -> None:
        if self.x_radius_m <= 0.0 or self.y_radius_m <= 0.0:
            raise ValueError("figure-8 radii must be positive")
        if not np.isclose(self.x_radius_m, 2.0 * self.y_radius_m):
            raise ValueError("symmetric circular figure-8 requires x_radius_m == 2 * y_radius_m")
        if self.altitude_m <= 0.0:
            raise ValueError("altitude_m must be positive")
        if self.speed_mps <= 0.0:
            raise ValueError("speed_mps must be positive")
        if self.sample_count <= 0:
            raise ValueError("sample_count must be positive")
        if self.laps <= 0:
            raise ValueError("laps must be positive")
        if self.lookahead_distance_m < 0.0:
            raise ValueError("lookahead_distance_m cannot be negative")
        if self.dense_samples_per_lap < 128:
            raise ValueError("dense_samples_per_lap must be at least 128")


def _dense_path(cfg: Figure8TrajectoryConfig) -> tuple[FloatArray, FloatArray, FloatArray]:
    dense_count = cfg.dense_samples_per_lap * cfg.laps + 1
    theta_grid = np.linspace(
        cfg.start_phase_rad,
        cfg.start_phase_rad + 2.0 * np.pi * cfg.laps,
        dense_count,
        dtype=np.float64,
    )
    positions = np.vstack(
        [figure8_position(theta, cfg.x_radius_m, cfg.y_radius_m, cfg.altitude_m) for theta in theta_grid]
    )
    segment_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    cumulative_distance = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    return theta_grid, positions, cumulative_distance


def _interpolate_positions(theta_values: FloatArray, cfg: Figure8TrajectoryConfig) -> FloatArray:
    return np.vstack(
        [figure8_position(theta, cfg.x_radius_m, cfg.y_radius_m, cfg.altitude_m) for theta in theta_values]
    )


def sample_figure8_trajectory(config: Figure8TrajectoryConfig | None = None) -> tuple[TrajectorySample, ...]:
    """Sample a tangent-aligned, level camera trajectory around the figure-8."""

    cfg = config or Figure8TrajectoryConfig()
    theta_grid, _positions, cumulative_distance = _dense_path(cfg)
    total_distance = float(cumulative_distance[-1])
    if total_distance <= 0.0:
        raise ValueError("figure-8 path length must be positive")

    if cfg.sample_count == 1:
        target_distance = np.array([0.0], dtype=np.float64)
    else:
        target_distance = np.linspace(0.0, total_distance, cfg.sample_count, dtype=np.float64)

    theta_samples = np.interp(target_distance, cumulative_distance, theta_grid)
    positions = _interpolate_positions(theta_samples, cfg)

    heading_theta = theta_samples
    if cfg.lookahead_distance_m > 0.0:
        heading_distance = np.minimum(target_distance + cfg.lookahead_distance_m, total_distance)
        heading_theta = np.interp(heading_distance, cumulative_distance, theta_grid)

    samples: list[TrajectorySample] = []
    for frame_index, (distance_m, theta, heading_ref_theta, position) in enumerate(
        zip(target_distance, theta_samples, heading_theta, positions, strict=True)
    ):
        tangent = figure8_tangent(heading_ref_theta, cfg.x_radius_m, cfg.y_radius_m)
        if cfg.lookahead_distance_m > 0.0 and heading_ref_theta != theta:
            lookahead_position = figure8_position(
                heading_ref_theta,
                cfg.x_radius_m,
                cfg.y_radius_m,
                cfg.altitude_m,
            )
            tangent = normalize_vector(lookahead_position - position, name="lookahead_tangent")

        timestamp_s = float(distance_m / cfg.speed_mps)
        lap_float = (theta - cfg.start_phase_rad) / (2.0 * np.pi)
        lap_index = min(cfg.laps - 1, max(0, int(np.floor(lap_float))))
        pose = CameraPose(
            timestamp_s=timestamp_s,
            position_m=position,
            yaw_rad=yaw_from_tangent(tangent),
            pitch_rad=0.0,
            roll_rad=0.0,
        )
        samples.append(
            TrajectorySample(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                pose=pose,
                tangent_world=tangent,
                progress=float(distance_m / total_distance),
                lap_index=lap_index,
            )
        )

    return tuple(samples)
