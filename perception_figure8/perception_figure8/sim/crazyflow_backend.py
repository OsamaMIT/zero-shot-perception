"""Crazyflow-backed simulation wrapper for the perception figure-8 test."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import jax.numpy as jnp
import mujoco
import numpy as np
from numpy.typing import NDArray

from crazyflow import Sim  # noqa: E402

from perception_figure8.course import gate_beam_boxes
from perception_figure8.types import CameraPose, CourseSpec, GateSpec, TrajectorySample
from perception_figure8.utils.transforms import rotation_matrix_to_quat_wxyz, yaw_to_gate_axes, yaw_to_quat_xyzw

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RenderedFrame:
    frame_index: int
    timestamp_s: float
    rgb: NDArray[np.uint8]
    scripted_pose: CameraPose
    camera_position_world: FloatArray
    camera_xmat_world: FloatArray


def _fmt(values: NDArray[np.floating] | tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def _gate_rotation_matrix(yaw_rad: float) -> FloatArray:
    right, up, normal = yaw_to_gate_axes(yaw_rad)
    return np.column_stack([right, up, normal])


def build_crazyflow_world_xml(course: CourseSpec, xml_path: str | Path) -> Path:
    """Write a MuJoCo XML world with static gate box beams for Crazyflow."""

    path = Path(xml_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gate_material = np.asarray(course.gates[0].color_rgb, dtype=np.float64) / 255.0
    gate_rgba = (*gate_material.tolist(), 1.0)

    lines: list[str] = [
        '<mujoco model="Perception figure8">',
        '  <option integrator="RK4" density="1.225" viscosity="1.8e-5" timestep="0.001"/>',
        '  <compiler inertiafromgeom="false" autolimits="true"/>',
        '  <statistic center="0 0 1.5" extent="9"/>',
        "  <visual>",
        '    <headlight diffuse="0.75 0.75 0.75" ambient="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>',
        '    <rgba haze="0.15 0.2 0.25 0" fog="1 1 1 0"/>',
        '    <map fogstart="0" fogend="0"/>',
        '    <global azimuth="-35" elevation="-25" ellipsoidinertia="true"/>',
        "  </visual>",
        "  <asset>",
        '    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.55" rgb2="0.08 0.09 0.1" width="512" height="3072"/>',
        '    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.28 0.31 0.34" rgb2="0.18 0.2 0.22" markrgb="0.55 0.55 0.55" width="512" height="512"/>',
        '    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="6 6" reflectance="0.08"/>',
        f'    <material name="gate_orange" rgba="{_fmt(gate_rgba)}" emission="0.18" specular="0.15"/>',
        "  </asset>",
        "  <worldbody>",
        '    <light name="main_light" pos="0 -4 7" dir="0 0 -1" diffuse="0.9 0.9 0.9" directional="true"/>',
        '    <light name="fill_light" pos="-4 3 5" dir="0 0 -1" diffuse="0.35 0.35 0.35" directional="true"/>',
        '    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>',
        '    <body name="static_gates">',
    ]

    for gate in course.gates:
        rotation = _gate_rotation_matrix(gate.yaw_rad)
        quat_wxyz = rotation_matrix_to_quat_wxyz(rotation)
        for beam in gate_beam_boxes(gate):
            size = beam.size_m / 2.0
            lines.append(
                f'      <geom name="{beam.name}" type="box" pos="{_fmt(beam.center_m)}" '
                f'quat="{_fmt(quat_wxyz)}" size="{_fmt(size)}" material="gate_orange" '
                'contype="0" conaffinity="0"/>'
            )

    lines.extend(["    </body>", "  </worldbody>", "</mujoco>", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class CrazyflowFigure8Sim:
    """Small adapter that renders scripted camera samples through Crazyflow."""

    def __init__(
        self,
        course: CourseSpec,
        *,
        width_px: int,
        height_px: int,
        seed: int = 0,
        xml_path: str | Path | None = None,
        camera_name: str = "fpv_cam:0",
    ) -> None:
        self.course = course
        self.width_px = int(width_px)
        self.height_px = int(height_px)
        self.camera_name = camera_name
        if xml_path is None:
            temp_dir = Path(tempfile.mkdtemp(prefix="perception_figure8_"))
            self.xml_path = temp_dir / "world.xml"
            self._owns_xml_dir = temp_dir
        else:
            self.xml_path = Path(xml_path)
            self._owns_xml_dir = None
        build_crazyflow_world_xml(course, self.xml_path)
        self.sim = Sim(n_worlds=1, n_drones=1, xml_path=self.xml_path, rng_key=seed)
        self.sim.seed(seed)
        self.camera_id = mujoco.mj_name2id(self.sim.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name)
        if self.camera_id < 0:
            available = [self.sim.mj_model.camera(i).name for i in range(self.sim.mj_model.ncam)]
            raise RuntimeError(f"Camera {self.camera_name!r} was not found. Available cameras: {available}")

    def close(self) -> None:
        self.sim.close()

    def set_scripted_drone_pose(self, pose: CameraPose) -> None:
        position = jnp.asarray(pose.position_m, dtype=jnp.float32)
        quat_xyzw = jnp.asarray(yaw_to_quat_xyzw(pose.yaw_rad), dtype=jnp.float32)
        zeros_3 = jnp.zeros((3,), dtype=jnp.float32)
        states = self.sim.data.states
        states = states.replace(
            pos=states.pos.at[0, 0].set(position),
            quat=states.quat.at[0, 0].set(quat_xyzw),
            vel=states.vel.at[0, 0].set(zeros_3),
            ang_vel=states.ang_vel.at[0, 0].set(zeros_3),
        )
        core = self.sim.data.core.replace(mjx_synced=jnp.asarray([False], dtype=jnp.bool_))
        self.sim.data = self.sim.data.replace(states=states, core=core)

    def render_sample(self, sample: TrajectorySample) -> RenderedFrame:
        self.set_scripted_drone_pose(sample.pose)
        rgb = self.sim.render(
            mode="rgb_array",
            camera=self.camera_name,
            width=self.width_px,
            height=self.height_px,
        )
        if rgb is None:
            raise RuntimeError("Crazyflow render returned None for rgb_array mode")
        camera_position = np.asarray(self.sim.mj_data.cam_xpos[self.camera_id], dtype=np.float64).copy()
        camera_xmat = np.asarray(self.sim.mj_data.cam_xmat[self.camera_id], dtype=np.float64).reshape(3, 3).copy()
        return RenderedFrame(
            frame_index=sample.frame_index,
            timestamp_s=sample.timestamp_s,
            rgb=np.asarray(rgb, dtype=np.uint8),
            scripted_pose=sample.pose,
            camera_position_world=camera_position,
            camera_xmat_world=camera_xmat,
        )

    def __enter__(self) -> "CrazyflowFigure8Sim":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
