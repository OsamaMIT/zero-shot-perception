"""Geometry helpers for square drone-racing gates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from perception_figure8.types import GateSpec
from perception_figure8.utils.transforms import yaw_to_gate_axes

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BoxBeam:
    """One rectangular beam of a square gate frame.

    ``size_m`` stores full x/y/z extents in the local gate frame:
    right, up, normal/depth.
    """

    name: str
    center_m: FloatArray
    size_m: FloatArray
    yaw_rad: float
    color_rgb: tuple[int, int, int]

    def __post_init__(self) -> None:
        center = np.asarray(self.center_m, dtype=np.float64)
        size = np.asarray(self.size_m, dtype=np.float64)
        if center.shape != (3,):
            raise ValueError(f"center_m must have shape (3,), got {center.shape}")
        if size.shape != (3,):
            raise ValueError(f"size_m must have shape (3,), got {size.shape}")
        if np.any(size <= 0.0):
            raise ValueError("all beam dimensions must be positive")
        object.__setattr__(self, "center_m", center)
        object.__setattr__(self, "size_m", size)
        object.__setattr__(self, "yaw_rad", float(self.yaw_rad))

    @property
    def half_size_m(self) -> FloatArray:
        return self.size_m / 2.0


def gate_inner_corners_local(inner_side_m: float = 1.5) -> FloatArray:
    """Return canonical inner opening corners in TL, TR, BR, BL order.

    Local gate frame convention:
    - x: gate-right
    - y: gate-up
    - z: gate-normal
    """

    if inner_side_m <= 0.0:
        raise ValueError("inner_side_m must be positive")
    half = inner_side_m / 2.0
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )


def gate_local_to_world(gate: GateSpec, local_points: FloatArray) -> FloatArray:
    points = np.asarray(local_points, dtype=np.float64)
    if points.ndim == 1:
        if points.shape != (3,):
            raise ValueError(f"single local point must have shape (3,), got {points.shape}")
        points_2d = points.reshape(1, 3)
        squeeze = True
    elif points.ndim == 2 and points.shape[1] == 3:
        points_2d = points
        squeeze = False
    else:
        raise ValueError(f"local_points must have shape (3,) or (N, 3), got {points.shape}")

    right, up, normal = yaw_to_gate_axes(gate.yaw_rad)
    rotation = np.column_stack([right, up, normal])
    world = gate.center_m + points_2d @ rotation.T
    return world[0] if squeeze else world


def gate_inner_corners_world(gate: GateSpec) -> FloatArray:
    return gate_local_to_world(gate, gate_inner_corners_local(gate.inner_side_m))


def gate_beam_boxes(gate: GateSpec) -> tuple[BoxBeam, BoxBeam, BoxBeam, BoxBeam]:
    """Represent a gate frame as four static box beams."""

    thickness = gate.frame_thickness_m
    half_inner = gate.inner_side_m / 2.0
    center_offset = half_inner + thickness / 2.0
    depth = gate.beam_depth_m

    beam_specs = (
        ("top", np.array([0.0, center_offset, 0.0]), np.array([gate.outer_side_m, thickness, depth])),
        ("bottom", np.array([0.0, -center_offset, 0.0]), np.array([gate.outer_side_m, thickness, depth])),
        ("left", np.array([-center_offset, 0.0, 0.0]), np.array([thickness, gate.inner_side_m, depth])),
        ("right", np.array([center_offset, 0.0, 0.0]), np.array([thickness, gate.inner_side_m, depth])),
    )

    return tuple(
        BoxBeam(
            name=f"{gate.gate_id}_{name}",
            center_m=gate_local_to_world(gate, local_center),
            size_m=size,
            yaw_rad=gate.yaw_rad,
            color_rgb=gate.color_rgb,
        )
        for name, local_center, size in beam_specs
    )
