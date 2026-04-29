#!/usr/bin/env python3
"""Run a short three-frame Crazyflow/perception smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from perception_figure8.pipeline import run_figure8_pipeline


def main() -> None:
    summary, run_dir = run_figure8_pipeline(PROJECT_ROOT / "configs/run/smoke_test.yaml", max_frames=3)
    print(f"Smoke run directory: {run_dir}")
    print(f"Frames: {summary.frame_count}")
    print(f"Detection rate: {summary.detection_rate:.3f}")
    print(f"Pose success rate: {summary.stable_pose_rate:.3f}")


if __name__ == "__main__":
    main()
