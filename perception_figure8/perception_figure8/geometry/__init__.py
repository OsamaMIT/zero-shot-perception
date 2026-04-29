"""Contour geometry and quadrilateral extraction."""

from .quads import (
    QuadCandidate,
    extract_quad_candidates,
    order_corners_tl_tr_br_bl,
    polygon_area,
    select_best_quad,
    validate_quad,
)

__all__ = [
    "QuadCandidate",
    "extract_quad_candidates",
    "order_corners_tl_tr_br_bl",
    "polygon_area",
    "select_best_quad",
    "validate_quad",
]
