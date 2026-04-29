#!/usr/bin/env python3
"""Print the key files produced by a perception run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    summary_path = run_dir / "logs/summary.json"
    if summary_path.exists():
        print(json.dumps(json.loads(summary_path.read_text(encoding="utf-8")), indent=2))
    print(f"Camera debug video: {run_dir / 'camera_debug.mp4'}")
    print(f"State view video: {run_dir / 'state_view.mp4'}")
    print(f"Debug panels: {run_dir / 'debug_panels'}")
    print(f"State views: {run_dir / 'state_views'}")
    print(f"Plots: {run_dir / 'plots'}")


if __name__ == "__main__":
    main()
