#!/usr/bin/env python3
"""Run the full Crazyflow-backed figure-8 perception test."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from perception_figure8.pipeline import run_figure8_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/run/easy_figure8_rgb.yaml"))
    parser.add_argument("--display", action="store_true", help="Show live OpenCV camera/state windows.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()

    summary, run_dir = run_figure8_pipeline(
        args.config,
        display=args.display,
        max_frames=args.max_frames,
        output_root=args.output_root,
    )
    print(f"Run directory: {run_dir}")
    print(f"Frames: {summary.frame_count}")
    print(f"Detection rate: {summary.detection_rate:.3f}")
    print(f"Pose success rate: {summary.stable_pose_rate:.3f}")
    print(f"Mean reprojection error px: {summary.mean_reprojection_error_px}")
    print(f"Mean translation error m: {summary.mean_translation_error_m}")
    print(f"Mean rotation error deg: {summary.mean_rotation_error_deg}")


if __name__ == "__main__":
    main()
