"""AI2-THOR-compatible MuJoCo environment using MolmoSpaces iTHOR MJCF assets."""

from mujoco_ai2thor.controller import Controller, Event, list_scenes
from mujoco_ai2thor.metrics import path_distance, vector_distance
from mujoco_ai2thor.platform import CloudRendering, Linux64, OSXIntel64
from mujoco_ai2thor.robots import (
    download_all_robots,
    download_robot,
    list_available_robots,
    list_downloaded_robots,
)

__all__ = [
    "CloudRendering",
    "Controller",
    "Event",
    "Linux64",
    "OSXIntel64",
    "download_all_robots",
    "download_robot",
    "list_available_robots",
    "list_downloaded_robots",
    "list_scenes",
    "path_distance",
    "vector_distance",
]
