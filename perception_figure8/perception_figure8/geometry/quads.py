"""Contour filtering, quadrilateral fitting, and corner ordering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class QuadCandidate:
    corners_px: FloatArray
    contour: NDArray[np.int32]
    area_px: float
    confidence: float
    source: str
    aspect_ratio: float
    rectangularity: float


def order_corners_tl_tr_br_bl(points: NDArray[np.floating]) -> FloatArray:
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    # Sorted by angle gives TL, TR, BR, BL in image coordinates for convex quads.
    if ordered[0, 1] > ordered[1, 1]:
        ordered[[0, 1]] = ordered[[1, 0]]
    if ordered[3, 1] < ordered[2, 1]:
        ordered[[2, 3]] = ordered[[3, 2]]
    top = ordered[:2][np.argsort(ordered[:2, 0])]
    bottom = ordered[2:][np.argsort(ordered[2:, 0])[::-1]]
    return np.vstack([top[0], top[1], bottom[0], bottom[1]]).astype(np.float64)


def polygon_area(points: NDArray[np.floating]) -> float:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _angle_rectangularity(corners: FloatArray) -> float:
    scores: list[float] = []
    for idx in range(4):
        prev_pt = corners[(idx - 1) % 4]
        pt = corners[idx]
        next_pt = corners[(idx + 1) % 4]
        a = prev_pt - pt
        b = next_pt - pt
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        cosine = abs(float(np.dot(a, b) / denom))
        scores.append(max(0.0, 1.0 - cosine))
    return float(np.mean(scores))


def validate_quad(corners: NDArray[np.floating], *, min_area_px: float = 100.0) -> tuple[bool, float, float, float]:
    quad = order_corners_tl_tr_br_bl(corners)
    area = polygon_area(quad)
    if area < min_area_px:
        return False, area, 0.0, 0.0
    contour = quad.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        return False, area, 0.0, 0.0
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    min_side = float(np.min(sides))
    max_side = float(np.max(sides))
    if min_side < 4.0:
        return False, area, 0.0, 0.0
    aspect_ratio = max_side / min_side
    if aspect_ratio > 2.2:
        return False, area, aspect_ratio, 0.0
    rectangularity = _angle_rectangularity(quad)
    if rectangularity < 0.70:
        return False, area, aspect_ratio, rectangularity
    return True, area, aspect_ratio, rectangularity


def _approx_quad(contour: NDArray[np.int32]) -> FloatArray | None:
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0.0:
        return None
    for eps_fraction in (0.015, 0.025, 0.04, 0.06):
        approx = cv2.approxPolyDP(contour, eps_fraction * perimeter, True)
        if len(approx) == 4:
            return order_corners_tl_tr_br_bl(approx.reshape(4, 2))
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    return order_corners_tl_tr_br_bl(box)


def _shrink_quad(corners: FloatArray, scale: float) -> FloatArray:
    center = corners.mean(axis=0)
    return center + (corners - center) * scale


def extract_quad_candidates(mask: NDArray[np.uint8], *, inner_to_outer_ratio: float = 1.5 / 2.7) -> tuple[QuadCandidate, ...]:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return ()
    hierarchy = hierarchy[0]
    candidates: list[QuadCandidate] = []
    image_area = float(mask.shape[0] * mask.shape[1])

    for idx, contour in enumerate(contours):
        contour_area = abs(float(cv2.contourArea(contour)))
        if contour_area < 60.0:
            continue
        quad = _approx_quad(contour)
        if quad is None:
            continue

        has_parent = hierarchy[idx][3] >= 0
        source = "inner_hole" if has_parent else "outer_frame"
        if not has_parent:
            quad = _shrink_quad(quad, inner_to_outer_ratio)

        ok, area, aspect, rectangularity = validate_quad(quad, min_area_px=80.0)
        if not ok:
            continue
        area_score = min(1.0, area / (0.20 * image_area))
        aspect_score = max(0.0, 1.0 - abs(aspect - 1.0) / 1.2)
        source_bonus = 0.25 if source == "inner_hole" else 0.0
        confidence = float(np.clip(0.45 * area_score + 0.30 * aspect_score + 0.25 * rectangularity + source_bonus, 0.0, 1.0))
        candidates.append(
            QuadCandidate(
                corners_px=quad,
                contour=contour,
                area_px=area,
                confidence=confidence,
                source=source,
                aspect_ratio=aspect,
                rectangularity=rectangularity,
            )
        )

    return tuple(sorted(candidates, key=lambda item: item.confidence, reverse=True))


def select_best_quad(candidates: tuple[QuadCandidate, ...]) -> QuadCandidate | None:
    return candidates[0] if candidates else None
