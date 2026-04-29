# Perception Figure-8

Lean perception-only validation project for indoor drone-racing gates in Crazyflow.

This is not an autonomy stack. It does not contain reinforcement learning, actor/critic code, learned segmentation, training loops, policy optimization, real hardware support, or flight control. The camera motion is scripted and deterministic so the project can focus on whether a classical RGB perception pipeline can detect gates and estimate their pose.

## What It Runs

The runnable pipeline:

1. Generates an easy planar symmetric circular figure-8 course with six static square gate frames.
2. Builds a Crazyflow/MuJoCo world containing those static gates.
3. Moves the simulated Crazyflie state along a slow scripted figure-8 path.
4. Renders RGB frames through Crazyflow's built-in `fpv_cam:0`.
5. Segments orange gate pixels with HSV thresholding and morphology.
6. Extracts gate-opening quadrilaterals from contour hierarchy.
7. Orders corners as top-left, top-right, bottom-right, bottom-left.
8. Solves gate pose with OpenCV PnP.
9. Compares estimated PnP state to Crazyflow/MuJoCo ground truth.
10. Saves RGB frames, masks, overlays, two debug videos, logs, and summary plots.

## Gate Model

Each gate is a square frame:

- Outer side length: `2.7 m`
- Inner opening side length: `1.5 m`
- Beam thickness: `(2.7 - 1.5) / 2 = 0.6 m`

The simulator world represents each gate with four static MuJoCo box beams:

- top
- bottom
- left
- right

PnP uses the four inner opening corners as canonical 3D object points.

## Figure-8 Course

The course path is two equal tangent circles:

```text
center crossover -> right circular lobe -> center crossover
                 -> left circular lobe  -> center crossover
```

The default course uses a `5.0 m` radius for each lobe, with circle centers at `(+5.0, 0.0)` and `(-5.0, 0.0)`. The full path spans about `20.0 m` in x and `10.0 m` in y, with adjacent gate-center spacing above `8.0 m`. Gates are placed by arc length along the two circles, so spacing stays even around both lobes. The camera trajectory uses the same circular path and is sampled by arc length for slow constant-speed motion.

## Views

The main run produces two synchronized views:

- Camera view: rendered RGB camera image with segmentation, selected contour, ordered detected corners, estimated PnP reprojection, and ground-truth projected corners.
- State view: top-down course plot with current camera position, target gate, estimated gate position from PnP, and numeric PnP-vs-ground-truth errors.

Use `--display` to show these as OpenCV windows while running. Without `--display`, the same views are saved to disk.

## Run

From the workspace root:

```bash
python perception_figure8/scripts/smoke_test_sim.py
```

Run the full configured figure-8 test:

```bash
python perception_figure8/scripts/run_figure8_test.py \
  --config perception_figure8/configs/run/easy_figure8_rgb.yaml
```

Show the two live windows:

```bash
python perception_figure8/scripts/run_figure8_test.py \
  --config perception_figure8/configs/run/easy_figure8_rgb.yaml \
  --display
```

Run a shorter check:

```bash
python perception_figure8/scripts/run_figure8_test.py --max-frames 60
```

The code sets `MUJOCO_GL=egl` by default for offscreen Crazyflow rendering.

## Outputs

Each run creates a timestamped directory under the configured output root, for example:

```text
runs/easy_figure8_rgb/YYYYMMDD_HHMMSS/
  crazyflow_world.xml
  rgb/
  masks/
  overlays/
  debug_panels/
  state_views/
  plots/
    error_vs_frame.png
    error_vs_distance.png
  logs/
    frames.jsonl
    run_metadata.json
    summary.json
  camera_debug.mp4
  state_view.mp4
```

The command-line summary reports:

- frame count
- detection rate
- pose success rate
- mean reprojection error
- mean translation error
- mean rotation error

The rotation metric accounts for the valid two-sided planar-gate ambiguity that appears when the camera sees the back side of a square frame.

## Tests

```bash
python -m pytest
```

The tests cover:

- gate corner model generation
- gate beam dimensions
- figure-8 course generation
- trajectory sampling
- corner ordering
- quadrilateral validation
- synthetic segmentation and quad extraction
- PnP shape and reprojection
- metric aggregation

## Simulator Assumptions

- Crazyflow is installed and importable.
- Crazyflow's `Sim.render(..., mode="rgb_array")` returns RGB arrays.
- The bundled Crazyflie model exposes `fpv_cam:0`.
- Static gates can be inserted through the MuJoCo XML world used by Crazyflow.

## Current Limitations

- Detection is intentionally classical and color-dependent.
- Pose estimates are only attempted when a plausible gate quadrilateral is found.
- The scripted camera follows the path tangent; gates are not always visible between passages, so the detection rate is expected to reflect visibility gaps.
- There is no Kalman filter, SLAM, controller, policy, or tracker beyond the current target gate.
