"""Course generation and gate geometry helpers."""

from .figure8 import Figure8CourseConfig, figure8_position, figure8_tangent, generate_figure8_course
from .geometry import (
    BoxBeam,
    gate_beam_boxes,
    gate_inner_corners_local,
    gate_inner_corners_world,
    gate_local_to_world,
)

__all__ = [
    "BoxBeam",
    "Figure8CourseConfig",
    "figure8_position",
    "figure8_tangent",
    "gate_beam_boxes",
    "gate_inner_corners_local",
    "gate_inner_corners_world",
    "gate_local_to_world",
    "generate_figure8_course",
]
