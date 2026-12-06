"""MuJoCo-backed drop-in alternative to AI2-THOR."""

from __future__ import annotations

import os
import sys

# Default to headless EGL rendering on Linux when no X11 DISPLAY is present.
if (
    sys.platform.startswith("linux")
    and "MUJOCO_GL" not in os.environ
    and not os.environ.get("DISPLAY")
):
    os.environ["MUJOCO_GL"] = "egl"

from mujoco_ai2thor.controller import Controller
from mujoco_ai2thor.event import Event
from mujoco_ai2thor.scenes import ithor_scenes, list_scenes

__all__ = ["Controller", "Event", "ithor_scenes", "list_scenes"]
__version__ = "0.1.0"
