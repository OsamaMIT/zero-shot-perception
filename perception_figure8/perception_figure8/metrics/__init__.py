"""Per-frame and run-level metric computation."""

from .evaluation import (
    FrameMetrics,
    aggregate_metrics,
    classify_segment,
    compute_frame_metrics,
    longest_success_span,
)

__all__ = [
    "FrameMetrics",
    "aggregate_metrics",
    "classify_segment",
    "compute_frame_metrics",
    "longest_success_span",
]
