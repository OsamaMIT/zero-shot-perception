"""Deterministic easy figure-8 course generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from perception_figure8.types import CourseSpec, GatePose, GateSpec
from perception_figure8.utils.transforms import normalize_vector, yaw_from_tangent

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Figure8CourseConfig:
    name: str = "easy_figure8"
    gate_count: int = 6
    x_radius_m: float = 10.0
    y_radius_m: float = 5.0
    altitude_m: float = 1.5
    gate_phase_offset_rad: float = float(np.pi / 6.0)
    outer_side_m: float = 2.7
    inner_side_m: float = 1.5
    beam_depth_m: float = 0.18
    gate_color_rgb: tuple[int, int, int] = (255, 80, 40)
    gate_spacing_by_arc_length: bool = True

    def __post_init__(self) -> None:
        if self.gate_count <= 0:
            raise ValueError("gate_count must be positive")
        if self.x_radius_m <= 0.0 or self.y_radius_m <= 0.0:
            raise ValueError("figure-8 radii must be positive")
        if not np.isclose(self.x_radius_m, 2.0 * self.y_radius_m):
            raise ValueError("symmetric circular figure-8 requires x_radius_m == 2 * y_radius_m")
        if self.altitude_m <= 0.0:
            raise ValueError("altitude_m must be positive")


def _figure8_planar(
    theta_rad: float,
    x_radius_m: float,
    y_radius_m: float,
) -> tuple[FloatArray, FloatArray]:
    """Return position/tangent on two symmetric tangent circular loops."""

    if not np.isclose(x_radius_m, 2.0 * y_radius_m):
        raise ValueError("symmetric circular figure-8 requires x_radius_m == 2 * y_radius_m")
    loop_radius = y_radius_m
    phase = (float(theta_rad) % (2.0 * np.pi)) / (2.0 * np.pi)
    if phase < 0.5:
        # Right lobe: clockwise from the center crossover and back.
        angle = np.pi - 4.0 * np.pi * phase
        center = np.array([loop_radius, 0.0], dtype=np.float64)
        dangle_dtheta = -2.0
    else:
        # Left lobe: counter-clockwise from the center crossover and back.
        angle = 4.0 * np.pi * (phase - 0.5)
        center = np.array([-loop_radius, 0.0], dtype=np.float64)
        dangle_dtheta = 2.0

    radial = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)
    position = center + loop_radius * radial
    tangent = loop_radius * np.array([-np.sin(angle), np.cos(angle)], dtype=np.float64) * dangle_dtheta
    return position, tangent


def figure8_position(
    theta_rad: float,
    x_radius_m: float,
    y_radius_m: float,
    altitude_m: float,
) -> FloatArray:
    """Symmetric circular figure-8 path point."""

    xy, _ = _figure8_planar(theta_rad, x_radius_m, y_radius_m)
    return np.array(
        [
            xy[0],
            xy[1],
            altitude_m,
        ],
        dtype=np.float64,
    )


def figure8_tangent(
    theta_rad: float,
    x_radius_m: float,
    y_radius_m: float,
) -> FloatArray:
    """Unit tangent for ``figure8_position`` at theta."""

    _, tangent_xy = _figure8_planar(theta_rad, x_radius_m, y_radius_m)
    tangent = np.array([tangent_xy[0], tangent_xy[1], 0.0], dtype=np.float64)
    return normalize_vector(tangent, name="figure8_tangent")


def _arc_length_thetas(
    *,
    count: int,
    phase_offset_rad: float,
    x_radius_m: float,
    y_radius_m: float,
    altitude_m: float,
    dense_count: int = 4096,
) -> FloatArray:
    theta_grid = np.linspace(0.0, 2.0 * np.pi, dense_count + 1, dtype=np.float64)
    positions = np.vstack([figure8_position(theta, x_radius_m, y_radius_m, altitude_m) for theta in theta_grid])
    segment_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    cumulative_distance = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative_distance[-1])
    offset_fraction = (phase_offset_rad % (2.0 * np.pi)) / (2.0 * np.pi)
    target_distance = (offset_fraction * total) + np.arange(count, dtype=np.float64) * total / count
    target_distance = np.mod(target_distance, total)
    target_distance.sort()
    return np.interp(target_distance, cumulative_distance, theta_grid)


def generate_figure8_course(config: Figure8CourseConfig | None = None) -> CourseSpec:
    """Create static gates on an easy, wide, planar figure-8 course."""

    cfg = config or Figure8CourseConfig()
    if cfg.gate_spacing_by_arc_length:
        gate_thetas = _arc_length_thetas(
            count=cfg.gate_count,
            phase_offset_rad=cfg.gate_phase_offset_rad,
            x_radius_m=cfg.x_radius_m,
            y_radius_m=cfg.y_radius_m,
            altitude_m=cfg.altitude_m,
        )
    else:
        gate_thetas = cfg.gate_phase_offset_rad + np.arange(cfg.gate_count, dtype=np.float64) * (
            2.0 * np.pi / cfg.gate_count
        )

    gates: list[GateSpec] = []
    tangent_vectors: list[list[float]] = []
    for idx, theta in enumerate(gate_thetas):
        position = figure8_position(
            theta,
            cfg.x_radius_m,
            cfg.y_radius_m,
            cfg.altitude_m,
        )
        tangent = figure8_tangent(theta, cfg.x_radius_m, cfg.y_radius_m)
        tangent_vectors.append(tangent.tolist())
        pose = GatePose(
            gate_id=f"gate_{idx:02d}",
            position_m=position,
            yaw_rad=yaw_from_tangent(tangent),
        )
        gates.append(
            GateSpec(
                pose=pose,
                outer_side_m=cfg.outer_side_m,
                inner_side_m=cfg.inner_side_m,
                beam_depth_m=cfg.beam_depth_m,
                color_rgb=cfg.gate_color_rgb,
            )
        )

    return CourseSpec(
        name=cfg.name,
        gates=tuple(gates),
        altitude_m=cfg.altitude_m,
        x_radius_m=cfg.x_radius_m,
        y_radius_m=cfg.y_radius_m,
        metadata={
            "path": "symmetric_tangent_circles_figure8",
            "gate_thetas_rad": gate_thetas.tolist(),
            "gate_tangent_vectors": tangent_vectors,
            "gate_phase_offset_rad": cfg.gate_phase_offset_rad,
            "loop_radius_m": cfg.y_radius_m,
            "loop_centers_xy": [[cfg.y_radius_m, 0.0], [-cfg.y_radius_m, 0.0]],
            "gate_spacing_by_arc_length": cfg.gate_spacing_by_arc_length,
        },
    )
