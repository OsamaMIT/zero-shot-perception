"""Classical color segmentation for orange gate proposals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ColorRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


@dataclass(frozen=True)
class SegmentationConfig:
    color_space: str = "hsv"
    ranges: tuple[ColorRange, ...] = (ColorRange((0, 70, 60), (30, 255, 255)),)
    open_kernel_px: int = 3
    close_kernel_px: int = 7
    min_area_px: int = 150


@dataclass(frozen=True)
class ConnectedComponent:
    label: int
    area_px: int
    bbox_xywh: tuple[int, int, int, int]
    centroid_xy: tuple[float, float]


@dataclass(frozen=True)
class SegmentationResult:
    raw_mask: NDArray[np.uint8]
    clean_mask: NDArray[np.uint8]
    components: tuple[ConnectedComponent, ...]

    @property
    def mask_area_px(self) -> int:
        return int(np.count_nonzero(self.clean_mask))


def segmentation_config_from_dict(data: dict[str, Any]) -> SegmentationConfig:
    morphology = data.get("morphology", {})
    cc = data.get("connected_components", {})
    ranges = tuple(
        ColorRange(tuple(int(v) for v in item["lower"]), tuple(int(v) for v in item["upper"]))
        for item in data.get("ranges", [{"lower": [0, 70, 60], "upper": [30, 255, 255]}])
    )
    return SegmentationConfig(
        color_space=str(data.get("color_space", "hsv")).lower(),
        ranges=ranges,
        open_kernel_px=int(morphology.get("open_kernel_px", 3)),
        close_kernel_px=int(morphology.get("close_kernel_px", 7)),
        min_area_px=int(cc.get("min_area_px", 150)),
    )


def _convert_color_space(rgb: NDArray[np.uint8], color_space: str) -> NDArray[np.uint8]:
    if color_space == "hsv":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if color_space == "lab":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    if color_space == "rgb":
        return rgb
    raise ValueError(f"Unsupported color_space {color_space!r}")


def segment_gate_color(rgb: NDArray[np.uint8], config: SegmentationConfig) -> SegmentationResult:
    converted = _convert_color_space(rgb, config.color_space)
    raw_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for color_range in config.ranges:
        lower = np.asarray(color_range.lower, dtype=np.uint8)
        upper = np.asarray(color_range.upper, dtype=np.uint8)
        raw_mask = cv2.bitwise_or(raw_mask, cv2.inRange(converted, lower, upper))

    clean = raw_mask.copy()
    if config.open_kernel_px > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.open_kernel_px, config.open_kernel_px))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
    if config.close_kernel_px > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.close_kernel_px, config.close_kernel_px))
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
    kept = np.zeros_like(clean)
    components: list[ConnectedComponent] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < config.min_area_px:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        kept[labels == label] = 255
        components.append(
            ConnectedComponent(
                label=label,
                area_px=area,
                bbox_xywh=(x, y, w, h),
                centroid_xy=(float(centroids[label, 0]), float(centroids[label, 1])),
            )
        )

    return SegmentationResult(raw_mask=raw_mask, clean_mask=kept, components=tuple(components))
