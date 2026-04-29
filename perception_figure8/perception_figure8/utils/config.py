"""YAML configuration loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from perception_figure8.course import Figure8CourseConfig
from perception_figure8.trajectory import Figure8TrajectoryConfig
from perception_figure8.types import CameraIntrinsics


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}")
    data["_config_path"] = config_path
    return data


def resolve_config_path(base_file: str | Path, maybe_relative: str | Path) -> Path:
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return (Path(base_file).expanduser().resolve().parent / path).resolve()


def load_run_config(path: str | Path) -> dict[str, Any]:
    run_config = load_yaml(path)
    run_path = run_config["_config_path"]
    for key in ("course_config", "camera_config", "segmentation_config", "pnp_config"):
        if key in run_config:
            run_config[key] = resolve_config_path(run_path, run_config[key])
    return run_config


def camera_intrinsics_from_config(config: dict[str, Any]) -> CameraIntrinsics:
    image = config.get("image", {})
    width = int(image.get("width_px", 640))
    height = int(image.get("height_px", 480))
    intrinsics = config.get("intrinsics", {})

    if "fovy_deg" in intrinsics:
        fy = 0.5 * height / np.tan(np.deg2rad(float(intrinsics["fovy_deg"])) / 2.0)
        fx = float(intrinsics.get("fx_px", fy))
    else:
        fx = float(intrinsics.get("fx_px", 342.761))
        fy = float(intrinsics.get("fy_px", fx))

    cx = float(intrinsics.get("cx_px", width / 2.0))
    cy = float(intrinsics.get("cy_px", height / 2.0))
    dist = np.asarray(config.get("distortion", {}).get("coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    return CameraIntrinsics(
        width_px=width,
        height_px=height,
        fx_px=fx,
        fy_px=fy,
        cx_px=cx,
        cy_px=cy,
        dist_coeffs=dist,
    )


def course_config_from_yaml(path: str | Path) -> Figure8CourseConfig:
    data = load_yaml(path)
    gate = data.get("gate", {})
    return Figure8CourseConfig(
        name=str(data.get("name", "easy_figure8")),
        gate_count=int(data.get("gate_count", 6)),
        x_radius_m=float(data.get("x_radius_m", 10.0)),
        y_radius_m=float(data.get("y_radius_m", 5.0)),
        altitude_m=float(data.get("altitude_m", 1.5)),
        gate_phase_offset_rad=float(data.get("gate_phase_offset_rad", np.pi / 12.0)),
        outer_side_m=float(gate.get("outer_side_m", 2.7)),
        inner_side_m=float(gate.get("inner_side_m", 1.5)),
        beam_depth_m=float(gate.get("beam_depth_m", 0.18)),
        gate_color_rgb=tuple(int(v) for v in gate.get("color_rgb", [255, 80, 40])),
        gate_spacing_by_arc_length=bool(data.get("gate_spacing_by_arc_length", True)),
    )


def trajectory_config_from_run(run_config: dict[str, Any], course_config: Figure8CourseConfig) -> Figure8TrajectoryConfig:
    data = run_config.get("trajectory", {})
    return Figure8TrajectoryConfig(
        x_radius_m=float(data.get("x_radius_m", course_config.x_radius_m)),
        y_radius_m=float(data.get("y_radius_m", course_config.y_radius_m)),
        altitude_m=float(data.get("altitude_m", course_config.altitude_m)),
        speed_mps=float(data.get("speed_mps", 0.8)),
        sample_count=int(data.get("sample_count", 240)),
        laps=int(data.get("laps", 1)),
        start_phase_rad=float(data.get("start_phase_rad", 0.0)),
        lookahead_distance_m=float(data.get("lookahead_distance_m", 0.0)),
        dense_samples_per_lap=int(data.get("dense_samples_per_lap", 4096)),
    )
