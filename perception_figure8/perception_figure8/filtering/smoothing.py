"""Lightweight temporal smoothing and outlier rejection for PnP outputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perception_figure8.types import PnPResult


@dataclass(frozen=True)
class TemporalFilterConfig:
    enabled: bool = False
    alpha: float = 0.35
    max_reprojection_error_px: float = 8.0
    max_translation_jump_m: float = 0.75


class TemporalPoseFilter:
    def __init__(self, config: TemporalFilterConfig) -> None:
        self.config = config
        self._last: PnPResult | None = None

    def update(self, result: PnPResult) -> tuple[PnPResult, bool]:
        if not self.config.enabled:
            return result, result.success
        if not result.success or result.rvec is None or result.tvec is None or result.rotation_matrix is None:
            return (self._last if self._last is not None else result), False
        if result.reprojection_error_px is not None and result.reprojection_error_px > self.config.max_reprojection_error_px:
            return (self._last if self._last is not None else result), False
        if self._last is not None and self._last.tvec is not None:
            jump = float(np.linalg.norm(result.tvec - self._last.tvec))
            if jump > self.config.max_translation_jump_m:
                return self._last, False

        if self._last is None or self._last.rvec is None or self._last.tvec is None:
            self._last = result
            return result, True

        alpha = float(np.clip(self.config.alpha, 0.0, 1.0))
        rvec = alpha * result.rvec + (1.0 - alpha) * self._last.rvec
        tvec = alpha * result.tvec + (1.0 - alpha) * self._last.tvec
        filtered = PnPResult(
            success=True,
            method=f"{result.method}+exp_smooth",
            rvec=rvec,
            tvec=tvec,
            rotation_matrix=result.rotation_matrix,
            reprojection_error_px=result.reprojection_error_px,
            inlier_count=result.inlier_count,
        )
        self._last = filtered
        return filtered, True


def temporal_filter_config_from_dict(data: dict) -> TemporalFilterConfig:
    return TemporalFilterConfig(
        enabled=bool(data.get("enabled", False)),
        alpha=float(data.get("alpha", 0.35)),
        max_reprojection_error_px=float(data.get("max_reprojection_error_px", 8.0)),
        max_translation_jump_m=float(data.get("max_translation_jump_m", 0.75)),
    )
