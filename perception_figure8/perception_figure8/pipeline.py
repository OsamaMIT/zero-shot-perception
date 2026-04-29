"""End-to-end runnable figure-8 perception pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from perception_figure8.course import generate_figure8_course
from perception_figure8.filtering import TemporalPoseFilter, temporal_filter_config_from_dict
from perception_figure8.geometry import extract_quad_candidates, select_best_quad
from perception_figure8.logging import JsonlWriter, write_summary
from perception_figure8.metrics import FrameMetrics, aggregate_metrics, compute_frame_metrics
from perception_figure8.pnp import PnPConfig, pnp_config_from_dict, solve_gate_pnp
from perception_figure8.rendering import (
    create_run_directories,
    save_gray,
    save_rgb,
    select_target_gate,
    select_target_gate_matching_corners,
)
from perception_figure8.segmentation import segment_gate_color, segmentation_config_from_dict
from perception_figure8.sim import CrazyflowFigure8Sim
from perception_figure8.trajectory import sample_figure8_trajectory
from perception_figure8.types import PnPResult, RunMetrics
from perception_figure8.utils.config import (
    camera_intrinsics_from_config,
    course_config_from_yaml,
    load_run_config,
    load_yaml,
    trajectory_config_from_run,
)
from perception_figure8.visualization import make_camera_debug_panel, make_state_view, save_error_plots, write_video


def _maybe_show(window_name: str, rgb: np.ndarray, enabled: bool) -> bool:
    if not enabled:
        return False
    try:
        cv2.imshow(window_name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(1)
        return key == ord("q")
    except cv2.error:
        return True


def run_figure8_pipeline(
    config_path: str | Path,
    *,
    display: bool = False,
    max_frames: int | None = None,
    output_root: str | Path | None = None,
) -> tuple[RunMetrics, Path]:
    run_config = load_run_config(config_path)
    course_cfg = course_config_from_yaml(run_config["course_config"])
    camera_cfg = load_yaml(run_config["camera_config"])
    segmentation_cfg = segmentation_config_from_dict(load_yaml(run_config["segmentation_config"]))
    pnp_cfg: PnPConfig = pnp_config_from_dict(load_yaml(run_config["pnp_config"]))
    trajectory_cfg = trajectory_config_from_run(run_config, course_cfg)
    filter_cfg = temporal_filter_config_from_dict(run_config.get("filtering", {}))

    course = generate_figure8_course(course_cfg)
    trajectory = sample_figure8_trajectory(trajectory_cfg)
    if max_frames is None:
        max_frames = run_config.get("capture", {}).get("max_frames")
    if max_frames is not None:
        trajectory = trajectory[: int(max_frames)]

    intrinsics = camera_intrinsics_from_config(camera_cfg)
    output_root = output_root or run_config.get("output", {}).get("root", "runs/easy_figure8_rgb")
    run_dirs = create_run_directories(output_root)
    fps = float(run_config.get("capture", {}).get("fps", 15))

    metrics: list[FrameMetrics] = []
    camera_video_frames: list[np.ndarray] = []
    state_video_frames: list[np.ndarray] = []
    pose_filter = TemporalPoseFilter(filter_cfg)

    metadata: dict[str, Any] = {
        "config_path": str(Path(config_path).resolve()),
        "course": course.name,
        "gate_count": len(course.gates),
        "frame_count": len(trajectory),
        "intrinsics": intrinsics.camera_matrix,
        "filtering": filter_cfg,
    }
    write_summary(run_dirs.logs / "run_metadata.json", metadata)

    stop_requested = False
    with CrazyflowFigure8Sim(
        course,
        width_px=intrinsics.width_px,
        height_px=intrinsics.height_px,
        seed=int(run_config.get("seed", 0)),
        xml_path=run_dirs.root / "crazyflow_world.xml",
    ) as sim, JsonlWriter(run_dirs.logs / "frames.jsonl") as writer:
        for sample in trajectory:
            rendered = sim.render_sample(sample)
            target = select_target_gate(course, rendered, intrinsics)
            segmentation = segment_gate_color(rendered.rgb, segmentation_cfg)
            candidates = extract_quad_candidates(
                segmentation.clean_mask,
                inner_to_outer_ratio=target.gate.inner_side_m / target.gate.outer_side_m,
            )
            candidate = select_best_quad(candidates)
            if candidate is not None:
                target = select_target_gate_matching_corners(course, rendered, intrinsics, candidate.corners_px)

            if candidate is None:
                pnp_result = PnPResult(success=False, method=pnp_cfg.method)
                filtered_result = pnp_result
                filter_accepted = False
                detection_success = False
                confidence = 0.0
            else:
                detection_success = True
                confidence = candidate.confidence
                pnp_result = solve_gate_pnp(candidate.corners_px, target.gate, intrinsics, pnp_cfg)
                filtered_result, filter_accepted = pose_filter.update(pnp_result)

            metric = compute_frame_metrics(
                frame_index=sample.frame_index,
                timestamp_s=sample.timestamp_s,
                target_gate_id=target.gate.gate_id,
                detection_success=detection_success,
                candidate_confidence=confidence,
                segmentation_area_px=segmentation.mask_area_px,
                pnp_result=filtered_result,
                gt_tvec=target.gt_tvec,
                gt_rotation=target.gt_rotation,
                progress=sample.progress,
            )
            metrics.append(metric)

            rgb_path = run_dirs.rgb / f"frame_{sample.frame_index:05d}.png"
            mask_path = run_dirs.masks / f"mask_{sample.frame_index:05d}.png"
            overlay_path = run_dirs.overlays / f"overlay_{sample.frame_index:05d}.png"
            debug_path = run_dirs.debug / f"debug_{sample.frame_index:05d}.png"
            state_path = run_dirs.state / f"state_{sample.frame_index:05d}.png"

            camera_panel = make_camera_debug_panel(
                rendered.rgb,
                segmentation.clean_mask,
                candidate,
                filtered_result,
                target.gt_corners_px,
                target.gate,
                intrinsics,
            )
            state_panel = make_state_view(
                course=course,
                trajectory=trajectory,
                current_sample=sample,
                target_gate=target.gate,
                camera_position_world=rendered.camera_position_world,
                camera_xmat_world=rendered.camera_xmat_world,
                pnp_result=filtered_result,
                gt_tvec=target.gt_tvec,
                metric=metric,
            )

            save_rgb(rgb_path, rendered.rgb)
            save_gray(mask_path, segmentation.clean_mask)
            save_rgb(overlay_path, camera_panel[:, : intrinsics.width_px])
            save_rgb(debug_path, camera_panel)
            save_rgb(state_path, state_panel)
            camera_video_frames.append(camera_panel)
            state_video_frames.append(state_panel)

            writer.write(
                {
                    "frame_index": sample.frame_index,
                    "timestamp_s": sample.timestamp_s,
                    "target_gate_id": target.gate.gate_id,
                    "visible_gate_ids": target.visible_gate_ids,
                    "rgb_path": rgb_path,
                    "mask_path": mask_path,
                    "debug_path": debug_path,
                    "state_path": state_path,
                    "candidate_count": len(candidates),
                    "candidate_source": None if candidate is None else candidate.source,
                    "filter_accepted": filter_accepted,
                    "pnp_raw": pnp_result,
                    "pnp_filtered": filtered_result,
                    "gt_tvec": target.gt_tvec,
                    "metrics": metric,
                }
            )

            if _maybe_show("Camera View - segmentation and corners", camera_panel, display):
                stop_requested = True
            if _maybe_show("PnP State vs Ground Truth", state_panel, display):
                stop_requested = True
            if stop_requested:
                break

    if display:
        cv2.destroyAllWindows()

    summary = aggregate_metrics(metrics)
    write_summary(run_dirs.logs / "summary.json", summary)
    save_error_plots(metrics, run_dirs.plots)
    write_video(camera_video_frames, run_dirs.root / "camera_debug.mp4", fps)
    write_video(state_video_frames, run_dirs.root / "state_view.mp4", fps)
    return summary, run_dirs.root
