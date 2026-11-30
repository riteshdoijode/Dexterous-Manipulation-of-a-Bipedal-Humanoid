"""Headless rendering helpers.

On macOS, MuJoCo's classic renderer picks CGL (``MUJOCO_GL=cgl``); on Linux,
set ``MUJOCO_GL=egl`` or ``osmesa``. See NOTES.md.
"""
from __future__ import annotations

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402


def make_camera(lookat=(0.2, -0.1, 0.75), distance=2.1, azimuth=210.0, elevation=-15.0) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


class FrameRenderer:
    def __init__(self, model: mujoco.MjModel, width: int = 960, height: int = 540, camera: mujoco.MjvCamera | None = None):
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.camera = camera or make_camera()
        self.opt = mujoco.MjvOption()

    def render(self, data: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(data, camera=self.camera, scene_option=self.opt)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()


def save_png(img: np.ndarray, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, img)


def save_mp4(frames: list[np.ndarray], path: str | Path, fps: int = 30) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=7, macro_block_size=1)
