"""Classical color segmentation."""

from .color import (
    ColorRange,
    ConnectedComponent,
    SegmentationConfig,
    SegmentationResult,
    segment_gate_color,
    segmentation_config_from_dict,
)

__all__ = [
    "ColorRange",
    "ConnectedComponent",
    "SegmentationConfig",
    "SegmentationResult",
    "segment_gate_color",
    "segmentation_config_from_dict",
]
