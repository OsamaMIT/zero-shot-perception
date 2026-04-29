#!/usr/bin/env python3
"""Re-export a debug image directory as an MP4 video."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from perception_figure8.visualization import write_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_dir", help="Directory containing PNG debug frames.")
    parser.add_argument("output", help="Output MP4 path.")
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()
    frames = []
    for path in sorted(Path(args.image_dir).glob("*.png")):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    write_video(frames, args.output, args.fps)
    print(f"Wrote {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
