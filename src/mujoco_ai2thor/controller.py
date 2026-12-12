"""AI2-THOR compatible Controller and Event backed by MuJoCo + MolmoSpaces MJCF assets."""

from __future__ import annotations

import os

# Enable headless EGL rendering automatically when no X11 display is present.
if not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

import json
import math
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from mujoco_ai2thor.robots import (
    AGENT_MODE_TO_ROBOT,
    download_robot,
    load_robot_visual_spec,
    resolve_robot_xml,
)

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets" / "mujoco" / "scenes" / "ithor"

# Heuristic category traits matching AI2-THOR object properties
TOGGLEABLE_CATEGORIES = {
    "CoffeeMachine", "DeskLamp", "Faucet", "FloorLamp", "LightSwitch",
    "Microwave", "StoveBurner", "StoveKnob", "Television", "Toaster",
}
BREAKABLE_CATEGORIES = {
    "Bowl", "Cup", "Egg", "Mirror", "Mug", "Plate", "Statue", "Vase", "WineBottle", "Window",
}
SLICEABLE_CATEGORIES = {"Apple", "Bread", "Egg", "Lettuce", "Potato", "Tomato"}
COOKABLE_CATEGORIES = {"Bread", "Egg", "Potato", "Tomato"}
RECEPTACLE_CATEGORIES = {
    "Bowl", "Cabinet", "CoffeeMachine", "CounterTop", "Desk", "DiningTable",
    "Drawer", "Dresser", "Fridge", "Microwave", "Mug", "Oven", "Pan", "Plate",
    "Pot", "Shelf", "Sink", "SinkBasin", "Sofa", "StoveBurner", "Toaster", "TrashCan",
}


def list_scenes(assets_dir: str | Path | None = None) -> list[str]:
    """Return sorted list of available iTHOR scene names (e.g. 'FloorPlan1')."""
    scenes_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
    if not scenes_dir.is_dir():
        return []
    return sorted(p.name.replace("_physics.xml", "") for p in scenes_dir.glob("*_physics.xml"))


def _id_to_color(idx: int) -> tuple[int, int, int]:
    """Deterministic distinct RGB color for a 1-based object index."""
    r = (idx * 73 + 41) % 251 + 4
    g = (idx * 151 + 97) % 251 + 4
    b = (idx * 223 + 17) % 251 + 4
    return (r, g, b)


def _mj_to_thor_pos(pos: np.ndarray | list[float]) -> dict[str, float]:
    """Convert MuJoCo Z-up (x, y, z) to AI2-THOR Y-up (x, y=z_mj, z=y_mj)."""
    return {"x": float(pos[0]), "y": float(pos[2]), "z": float(pos[1])}


def _thor_to_mj_xy(pos: dict[str, float]) -> np.ndarray:
    """Convert AI2-THOR Y-up position dict to MuJoCo horizontal (x, y=z_thor)."""
    return np.array([float(pos["x"]), float(pos["z"])], dtype=np.float64)


def _thor_to_mj_yaw(thor_yaw_deg: float) -> float:
    """Convert AI2-THOR yaw (0=+Z_thor/+Y_mj, CW+) to MuJoCo azimuth (0=+X_mj, CCW+)."""
    return (90.0 - thor_yaw_deg) % 360.0


def _mj_quat_to_thor_euler(quat: np.ndarray) -> dict[str, float]:
    """Convert MuJoCo Z-up quaternion (w, x, y, z) to approximate AI2-THOR Y-up Euler degrees."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    # MuJoCo Z-up yaw around Z -> AI2-THOR yaw around Y
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    mj_yaw_deg = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    thor_yaw_deg = (90.0 - mj_yaw_deg) % 360.0
    return {"x": 0.0, "y": thor_yaw_deg, "z": 0.0}


@dataclass
class Event:
    """AI2-THOR-compatible step result (supports single-agent and multi-agent `.events`)."""

    metadata: dict[str, Any]
    frame: np.ndarray
    depth_frame: np.ndarray | None = None
    instance_segmentation_frame: np.ndarray | None = None
    instance_detections2D: dict[str, list[int]] | None = None
    color_to_object_id: dict[tuple[int, int, int], str] = field(default_factory=dict)
    third_party_camera_frames: list[np.ndarray] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.events:
            self.events = [self]

    @property
    def cv2img(self) -> np.ndarray:
        """BGR image for OpenCV compatibility."""
        return self.frame[:, :, ::-1]

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        """Return object metadata matching *object_id* if present."""
        for obj in self.metadata.get("objects", []):
            if obj["objectId"] == object_id:
                return obj
        return None

    def objects_by_type(self, object_type: str) -> list[dict[str, Any]]:
        """Return all objects matching *object_type*."""
        return [o for o in self.metadata.get("objects", []) if o["objectType"] == object_type]


@dataclass
class _AgentState:
    pos: np.ndarray
    thor_yaw_deg: float = 0.0  # AI2-THOR convention: 0=+Z_thor (+Y_mj), CW+ (RotateRight+)
    thor_horizon_deg: float = 0.0  # AI2-THOR convention: positive=LookDown, negative=LookUp
    is_standing: bool = True
    held_object_id: str | None = None
    hand_offset: np.ndarray = field(
        default_factory=lambda: np.array([0.55, 0.0, -0.20], dtype=np.float64)
    )


@dataclass
class _SceneObject:
    hash_name: str
    object_id: str
    asset_id: str
    category: str
    is_static: bool
    root_body_id: int
    body_ids: set[int]
    free_qpos_adr: int | None
    free_dof_adr: int | None
    joint_ids: list[int] = field(default_factory=list)
    color: tuple[int, int, int] = (255, 255, 255)
    is_open: bool = False
    openness: float = 0.0
    is_toggled: bool = False
    is_broken: bool = False
    is_sliced: bool = False
    is_dirty: bool = False
    is_cooked: bool = False
    is_filled: bool = False


class Controller:
    """Self-contained AI2-THOR-compatible Controller using MuJoCo and MolmoSpaces MJCF assets."""

    def __init__(
        self,
        scene: str = "FloorPlan1",
        width: int = 640,
        height: int = 480,
        fieldOfView: float = 60.0,
        gridSize: float = 0.25,
        rotateStepDegrees: float = 90.0,
        visibilityDistance: float = 1.5,
        renderDepthImage: bool = False,
        renderInstanceSegmentation: bool = False,
        renderClassImage: bool = False,
        renderNormalsImage: bool = False,
        snapToGrid: bool = True,
        agentMode: str = "default",
        agentCount: int = 1,
        robot_type: str | None = None,
        auto_download_robot: bool = False,
        assets_dir: str | Path | None = None,
        physics_steps_per_action: int = 10,
        agent_eye_height: float = 1.55,
        **ignored_kwargs: Any,
    ) -> None:
        self.scenes_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
        self.width = width
        self.height = height
        self.field_of_view = fieldOfView
        self.grid_size = gridSize
        self.rotate_step_degrees = rotateStepDegrees
        self.visibility_distance = visibilityDistance
        self.render_depth = renderDepthImage
        self.render_segmentation = renderInstanceSegmentation
        self.render_class = renderClassImage
        self.render_normals = renderNormalsImage
        self.snap_to_grid = snapToGrid
        self.agent_mode = agentMode
        self.robot_type = robot_type or AGENT_MODE_TO_ROBOT.get(agentMode, "rby1")
        self.auto_download_robot = auto_download_robot
        self.agent_count = max(1, int(agentCount))
        self.physics_steps = physics_steps_per_action
        self.standing_eye_height = agent_eye_height
        self.crouch_eye_height = max(0.75, agent_eye_height - 0.55)
        self._auto_sim = True

        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self._lock = threading.RLock()
        self._renderers_by_thread: dict[
            int, tuple[mujoco.Renderer, mujoco.Renderer | None, mujoco.Renderer]
        ] = {}
        self._objects: dict[str, _SceneObject] = {}
        self._body_to_obj_id: dict[int, str] = {}
        self._agents: list[_AgentState] = []
        self._agent_geom_ids: list[list[int]] = []
        self._agent_mocap_ids: list[int] = []
        self._third_party_cameras: list[dict[str, Any]] = []
        self._cached_nav_grid: tuple[float, list[tuple[float, float]]] | None = None

        self.scene_name = scene
        self.last_event = self.reset(scene)

    @property
    def scenes_in_build(self) -> list[str]:
        """List all available iTHOR scenes in the local MolmoSpaces assets."""
        return list_scenes(self.scenes_dir)

    def ithor_scenes(
        self,
        include_kitchens: bool = True,
        include_living_rooms: bool = True,
        include_bedrooms: bool = True,
        include_bathrooms: bool = True,
    ) -> list[str]:
        """Return available iTHOR scene names filtered by room type."""
        scenes = []
        for s in self.scenes_in_build:
            digits = "".join(c for c in s if c.isdigit())
            if not digits:
                continue
            num = int(digits)
            if 1 <= num <= 30 and include_kitchens:
                scenes.append(s)
            elif 201 <= num <= 230 and include_living_rooms:
                scenes.append(s)
            elif 301 <= num <= 330 and include_bedrooms:
                scenes.append(s)
            elif 401 <= num <= 430 and include_bathrooms:
                scenes.append(s)
        return scenes

    def _resolve_scene_files(self, scene: str) -> tuple[Path, Path]:
        name = scene[:-4] if scene.endswith(".xml") else scene
        if not name.endswith("_physics"):
            name = f"{name}_physics"
        xml_path = self.scenes_dir / f"{name}.xml"
        meta_path = self.scenes_dir / f"{name}_metadata.json"
        if not xml_path.is_file():
            raise FileNotFoundError(
                f"Scene MJCF '{xml_path}' not found. "
                "Download MolmoSpaces iTHOR assets via: "
                "uv run python download.py assets --data_source_dir mujoco/scenes/ithor/20251217 --no-versioned -y"
            )
        return xml_path, meta_path

    def _init_agents(self, agent_count: int) -> None:
        self.agent_count = max(1, agent_count)
        reachable = self.get_reachable_positions()
        center = self.model.stat.center[:2]
        if reachable:
            sorted_r = sorted(
                reachable,
                key=lambda p: (p["x"] - center[0]) ** 2 + (p["z"] - center[1]) ** 2,
            )
            self._agents = [
                _AgentState(
                    pos=np.array(
                        [
                            sorted_r[min(i, len(sorted_r) - 1)]["x"],
                            sorted_r[min(i, len(sorted_r) - 1)]["z"],
                            self.standing_eye_height,
                        ],
                        dtype=np.float64,
                    )
                )
                for i in range(self.agent_count)
            ]
        else:
            self._agents = [
                _AgentState(
                    pos=np.array(
                        [float(center[0]), float(center[1]), self.standing_eye_height],
                        dtype=np.float64,
                    )
                )
                for _ in range(self.agent_count)
            ]

    def _compile_model_with_agents(self, xml_path: Path, num_agents: int) -> mujoco.MjModel:
        """Load MJCF via MjSpec and inject visible 3D robot mocap bodies for each agent."""
        spec = mujoco.MjSpec.from_file(str(xml_path))
        robots_dir = self.scenes_dir.parent.parent / "robots"
        robot_xml = resolve_robot_xml(self.robot_type, robots_dir=robots_dir)
        if robot_xml is None and self.auto_download_robot:
            robot_xml = download_robot(self.robot_type, assets_root=self.scenes_dir.parents[2])

        if robot_xml is not None and robot_xml.is_file():
            for i in range(num_agents):
                mocap_b = spec.worldbody.add_body(name=f"__agent_{i}__", mocap=True, pos=[0, 0, 0])
                mount = mocap_b.add_site(name=f"__agent_{i}_mount__")
                spec.attach(
                    load_robot_visual_spec(robot_xml),
                    prefix=f"__agent_{i}__/",
                    site=mount,
                )
            return spec.compile()

        palette = [
            [0.18, 0.52, 0.95, 1.0],
            [0.95, 0.45, 0.15, 1.0],
            [0.15, 0.78, 0.45, 1.0],
            [0.75, 0.30, 0.90, 1.0],
        ]
        for i in range(num_agents):
            color = palette[i % len(palette)]
            b = spec.worldbody.add_body(name=f"__agent_{i}__", mocap=True, pos=[0, 0, 0])
            b.add_geom(
                name=f"__agent_{i}_base__",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.19, 0.07, 0.0],
                pos=[0.0, 0.0, 0.07],
                rgba=color,
                contype=0,
                conaffinity=0,
            )
            b.add_geom(
                name=f"__agent_{i}_head__",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.12, 0.14, 0.09],
                pos=[0.02, 0.0, 1.40],
                rgba=color,
                contype=0,
                conaffinity=0,
            )
        return spec.compile()

    def _index_agent_bodies(self, num_agents: int) -> None:
        self._agent_mocap_ids = []
        self._agent_geom_ids = []
        for i in range(num_agents):
            prefix = f"__agent_{i}__"
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, prefix)
            mocap_id = int(self.model.body_mocapid[bid]) if bid >= 0 else -1
            self._agent_mocap_ids.append(mocap_id)
            gids = [
                g
                for g in range(self.model.ngeom)
                if self.model.body(int(self.model.geom_bodyid[g])).name.startswith(prefix)
            ]
            self._agent_geom_ids.append(gids)

    def _sync_agent_mocap_poses(self) -> None:
        for i, ag in enumerate(self._agents):
            if i < len(self._agent_mocap_ids) and self._agent_mocap_ids[i] >= 0:
                mid = self._agent_mocap_ids[i]
                self.data.mocap_pos[mid] = [float(ag.pos[0]), float(ag.pos[1]), 0.0]
                half = math.radians(_thor_to_mj_yaw(ag.thor_yaw_deg)) * 0.5
                self.data.mocap_quat[mid] = [math.cos(half), 0.0, 0.0, math.sin(half)]

    def reset(self, scene: str | None = None, **kwargs: Any) -> Event:
        """Load or reset *scene* and place agent(s) at collision-free starting poses."""
        if scene is not None:
            self.scene_name = scene
        if "agentCount" in kwargs:
            self.agent_count = max(1, int(kwargs["agentCount"]))

        self.stop()
        xml_path, meta_path = self._resolve_scene_files(self.scene_name)

        self.model = self._compile_model_with_agents(xml_path, self.agent_count)
        self.model.vis.global_.fovy = self.field_of_view
        self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), self.width)
        self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), self.height)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._index_agent_bodies(self.agent_count)

        self._get_renderers()

        self._load_objects(meta_path)
        self._third_party_cameras.clear()
        self._cached_nav_grid = None
        self._init_agents(self.agent_count)
        self._sync_agent_mocap_poses()
        mujoco.mj_forward(self.model, self.data)

        self.last_event = self._build_multi_event("Initialize", True, "", active_agent=0)
        return self.last_event

    def _load_objects(self, meta_path: Path) -> None:
        self._objects.clear()
        self._body_to_obj_id.clear()
        if not meta_path.is_file():
            return
        with open(meta_path, "r") as f:
            raw = json.load(f)

        for idx, (hash_name, info) in enumerate(raw.get("objects", {}).items(), start=1):
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, hash_name)
            if body_id < 0:
                continue

            body_ids: set[int] = {int(body_id)}
            for b_name in info.get("name_map", {}).get("bodies", {}):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b_name)
                if bid >= 0:
                    body_ids.add(int(bid))

            free_qpos_adr: int | None = None
            free_dof_adr: int | None = None
            jnt_num = self.model.body_jntnum[body_id]
            jnt_adr = self.model.body_jntadr[body_id]
            for j in range(jnt_adr, jnt_adr + jnt_num):
                if int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    free_qpos_adr = int(self.model.jnt_qposadr[j])
                    free_dof_adr = int(self.model.jnt_dofadr[j])
                    break

            joint_ids: list[int] = []
            for j_name in info.get("name_map", {}).get("joints", {}):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j_name)
                if jid >= 0 and int(self.model.jnt_type[jid]) in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    joint_ids.append(int(jid))

            obj_id = info.get("object_id", hash_name)
            self._objects[obj_id] = _SceneObject(
                hash_name=hash_name,
                object_id=obj_id,
                asset_id=info.get("asset_id", ""),
                category=info.get("category", "Unknown"),
                is_static=bool(info.get("is_static", True)),
                root_body_id=int(body_id),
                body_ids=body_ids,
                free_qpos_adr=free_qpos_adr,
                free_dof_adr=free_dof_adr,
                joint_ids=joint_ids,
                color=_id_to_color(idx),
            )
            for bid in body_ids:
                self._body_to_obj_id[bid] = obj_id

    @staticmethod
    def _forward_vec(agent: _AgentState, include_pitch: bool = False) -> np.ndarray:
        mj_yaw = math.radians(_thor_to_mj_yaw(agent.thor_yaw_deg))
        mj_pitch = math.radians(-agent.thor_horizon_deg) if include_pitch else 0.0
        cp = math.cos(mj_pitch)
        return np.array(
            [cp * math.cos(mj_yaw), cp * math.sin(mj_yaw), math.sin(mj_pitch)],
            dtype=np.float64,
        )

    @staticmethod
    def _right_vec(agent: _AgentState) -> np.ndarray:
        mj_yaw = math.radians(_thor_to_mj_yaw(agent.thor_yaw_deg))
        return np.array([math.sin(mj_yaw), -math.cos(mj_yaw), 0.0], dtype=np.float64)

    def _is_position_free(
        self,
        xy: np.ndarray,
        radius: float = 0.28,
        ignore_agent: _AgentState | None = None,
        check_agents: bool = True,
    ) -> bool:
        if check_agents:
            for other in self._agents:
                if other is ignore_agent:
                    continue
                if math.hypot(float(xy[0] - other.pos[0]), float(xy[1] - other.pos[1])) < 0.55:
                    return False

        geomid_out = np.zeros(1, dtype=np.int32)
        floor_hit = mujoco.mj_ray(
            self.model,
            self.data,
            np.array([xy[0], xy[1], 1.0], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            None,
            1,
            -1,
            geomid_out,
        )
        if floor_hit < 0 or floor_hit > 1.3:
            return False

        for z in (0.45, 1.0):
            origin = np.array([xy[0], xy[1], z], dtype=np.float64)
            for k in range(8):
                ang = k * (math.pi / 4.0)
                direction = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                dist = mujoco.mj_ray(
                    self.model, self.data, origin, direction, None, 1, -1, geomid_out
                )
                if 0.0 <= dist < radius:
                    return False
        return True

    def get_reachable_positions(self, grid_size: float | None = None) -> list[dict[str, float]]:
        """Sample collision-free floor positions in AI2-THOR Y-up coordinates."""
        step = grid_size or self.grid_size
        xs = self.data.geom_xpos[:, 0]
        ys = self.data.geom_xpos[:, 1]
        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())

        positions: list[dict[str, float]] = []
        x = math.ceil(min_x / step) * step
        while x <= max_x:
            y = math.ceil(min_y / step) * step
            while y <= max_y:
                if self._is_position_free(np.array([x, y], dtype=np.float64), check_agents=False):
                    positions.append({"x": round(x, 3), "y": self.standing_eye_height, "z": round(y, 3)})
                y += step
            x += step
        return positions

    def _is_segment_free(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        ignore_agent: _AgentState | None = None,
    ) -> bool:
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        steps = max(1, int(math.ceil(dist / 0.15)))
        for s in range(1, steps + 1):
            t = s / steps
            pt = np.array([p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t], dtype=np.float64)
            if not self._is_position_free(pt, ignore_agent=ignore_agent):
                return False
        return True

    def _next_nav_waypoint(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        ignore_agent: _AgentState | None = None,
    ) -> np.ndarray:
        """Compute next collision-free waypoint from *start_xy* toward *goal_xy* via BFS."""
        if self._cached_nav_grid is None or self._cached_nav_grid[0] != self.grid_size:
            pts = [(p["x"], p["z"]) for p in self.get_reachable_positions()]
            self._cached_nav_grid = (self.grid_size, pts)
        pts = self._cached_nav_grid[1]
        if not pts:
            return goal_xy

        sx, sy = float(start_xy[0]), float(start_xy[1])
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        start_idx = min(range(len(pts)), key=lambda i: (pts[i][0] - sx) ** 2 + (pts[i][1] - sy) ** 2)
        goal_idx = min(range(len(pts)), key=lambda i: (pts[i][0] - gx) ** 2 + (pts[i][1] - gy) ** 2)
        if start_idx == goal_idx:
            return goal_xy

        max_edge = self.grid_size * 1.45
        q = deque([start_idx])
        parent: dict[int, int | None] = {start_idx: None}
        while q:
            cur = q.popleft()
            if cur == goal_idx:
                break
            cx, cy = pts[cur]
            for nxt, (nx, ny) in enumerate(pts):
                if nxt not in parent and math.hypot(nx - cx, ny - cy) <= max_edge:
                    if self._is_segment_free((cx, cy), (nx, ny), ignore_agent=ignore_agent):
                        parent[nxt] = cur
                        q.append(nxt)

        if goal_idx not in parent:
            return goal_xy

        node = goal_idx
        while parent[node] is not None and parent[node] != start_idx:
            node = parent[node]  # type: ignore[assignment]
        return np.array(pts[node], dtype=np.float64)

    def _move(self, agent: _AgentState, delta_xy: np.ndarray, force_action: bool = False) -> tuple[bool, str]:
        dist = float(np.linalg.norm(delta_xy))
        if dist < 1e-6:
            return True, ""

        target = agent.pos[:2] + delta_xy
        if force_action and self._is_position_free(target, ignore_agent=agent):
            agent.pos[0] = float(target[0])
            agent.pos[1] = float(target[1])
            return True, ""

        steps = max(1, int(math.ceil(dist / 0.1)))
        cur = agent.pos[:2].copy()
        inc = delta_xy / steps
        for _ in range(steps):
            nxt = cur + inc
            if not self._is_position_free(nxt, ignore_agent=agent):
                return False, "Blocked by obstacle or out of floor bounds."
            cur = nxt

        agent.pos[0] = float(cur[0])
        agent.pos[1] = float(cur[1])
        return True, ""

    def _update_held_objects(self) -> None:
        for agent in self._agents:
            if agent.held_object_id is None:
                continue
            obj = self._objects.get(agent.held_object_id)
            if obj is None or obj.free_qpos_adr is None:
                continue
            fwd = self._forward_vec(agent, include_pitch=True)
            right = self._right_vec(agent)
            up = np.cross(right, fwd)
            hand_pos = (
                agent.pos
                + fwd * agent.hand_offset[0]
                + right * agent.hand_offset[1]
                + up * agent.hand_offset[2]
            )
            adr = obj.free_qpos_adr
            self.data.qpos[adr : adr + 3] = hand_pos
            if obj.free_dof_adr is not None:
                self.data.qvel[obj.free_dof_adr : obj.free_dof_adr + 6] = 0.0

    def _find_target_object(
        self,
        agent: _AgentState,
        object_id: str | None,
        require_pickupable: bool = False,
        require_openable: bool = False,
        force_action: bool = False,
    ) -> tuple[_SceneObject | None, str]:
        if object_id is not None:
            obj = self._objects.get(object_id)
            if obj is None:
                return None, f"Object '{object_id}' not found."
            dist = float(np.linalg.norm(self.data.xpos[obj.root_body_id] - agent.pos))
            if not force_action and dist > self.visibility_distance + 0.75:
                return None, f"Object '{object_id}' is too far ({dist:.2f}m)."
            return obj, ""

        fwd = self._forward_vec(agent, include_pitch=True)
        best_obj: _SceneObject | None = None
        best_score = float("inf")
        for obj in self._objects.values():
            if require_pickupable and (obj.is_static or obj.free_qpos_adr is None):
                continue
            if require_openable and not obj.joint_ids:
                continue
            vec = self.data.xpos[obj.root_body_id] - agent.pos
            dist = float(np.linalg.norm(vec))
            if (not force_action and dist > self.visibility_distance) or dist < 1e-4:
                continue
            if float(np.dot(vec / dist, fwd)) < 0.35:
                continue
            if dist < best_score:
                best_score = dist
                best_obj = obj

        if best_obj is None:
            return None, "No matching interactable object within reach."
        return best_obj, ""

    def step(self, action: str | dict[str, Any], **kwargs: Any) -> Event:
        """Execute an AI2-THOR action and return the resulting Event."""
        if isinstance(action, dict):
            params = dict(action)
            action_name = str(params.pop("action"))
            params.update(kwargs)
        else:
            action_name = action
            params = kwargs

        agent_id = int(params.get("agentId", 0))
        if not (0 <= agent_id < len(self._agents)):
            agent_id = 0
        agent = self._agents[agent_id]
        force_action = bool(params.get("forceAction", False))

        success = True
        error_msg = ""
        action_return: Any = None

        if action_name == "Initialize":
            if "gridSize" in params:
                self.grid_size = float(params["gridSize"])
            if "rotateStepDegrees" in params:
                self.rotate_step_degrees = float(params["rotateStepDegrees"])
            if "visibilityDistance" in params:
                self.visibility_distance = float(params["visibilityDistance"])
            if "fieldOfView" in params:
                self.field_of_view = float(params["fieldOfView"])
                self.model.vis.global_.fovy = self.field_of_view
            if "agentCount" in params:
                new_count = max(1, int(params["agentCount"]))
                if new_count != len(self._agent_mocap_ids):
                    return self.reset(self.scene_name, agentCount=new_count)
                self._init_agents(new_count)
        elif action_name in ("Pass", "Done"):
            pass
        elif action_name == "MoveAhead":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(agent, self._forward_vec(agent)[:2] * mag, force_action=force_action)
        elif action_name == "MoveBack":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(agent, -self._forward_vec(agent)[:2] * mag, force_action=force_action)
        elif action_name == "MoveRight":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(agent, self._right_vec(agent)[:2] * mag, force_action=force_action)
        elif action_name == "MoveLeft":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(agent, -self._right_vec(agent)[:2] * mag, force_action=force_action)
        elif action_name == "RotateLeft":
            deg = float(params.get("degrees", self.rotate_step_degrees))
            agent.thor_yaw_deg = (agent.thor_yaw_deg - deg) % 360.0
        elif action_name == "RotateRight":
            deg = float(params.get("degrees", self.rotate_step_degrees))
            agent.thor_yaw_deg = (agent.thor_yaw_deg + deg) % 360.0
        elif action_name == "LookUp":
            deg = float(params.get("degrees", 30.0))
            agent.thor_horizon_deg = max(-60.0, agent.thor_horizon_deg - deg)
        elif action_name == "LookDown":
            deg = float(params.get("degrees", 30.0))
            agent.thor_horizon_deg = min(60.0, agent.thor_horizon_deg + deg)
        elif action_name == "Crouch":
            agent.is_standing = False
            agent.pos[2] = self.crouch_eye_height
        elif action_name == "Stand":
            agent.is_standing = True
            agent.pos[2] = self.standing_eye_height
        elif action_name in ("Teleport", "TeleportFull"):
            pos = params.get("position")
            if pos is not None:
                target_xy = _thor_to_mj_xy(pos)
                if force_action or self._is_position_free(target_xy, radius=0.28, ignore_agent=agent):
                    agent.pos[0] = float(target_xy[0])
                    agent.pos[1] = float(target_xy[1])
                    if "y" in pos:
                        agent.pos[2] = float(pos["y"])
                else:
                    success, error_msg = False, "Teleport target position is blocked."
            if success and "rotation" in params:
                rot = params["rotation"]
                agent.thor_yaw_deg = float(rot["y"] if isinstance(rot, dict) else rot) % 360.0
            if success and "horizon" in params:
                agent.thor_horizon_deg = max(-60.0, min(60.0, float(params["horizon"])))
            if success and "standing" in params:
                agent.is_standing = bool(params["standing"])
                agent.pos[2] = (
                    self.standing_eye_height if agent.is_standing else self.crouch_eye_height
                )
        elif action_name == "ObjectNavExpertAction":
            target_pos = params.get("position")
            if target_pos is None:
                success, error_msg = False, "ObjectNavExpertAction requires 'position'."
            else:
                target_xy = _thor_to_mj_xy(target_pos)
                dist = float(np.linalg.norm(target_xy - agent.pos[:2]))
                if dist <= max(0.25, self.grid_size * 0.9):
                    action_return = None
                else:
                    waypoint_xy = self._next_nav_waypoint(agent.pos[:2], target_xy, ignore_agent=agent)
                    delta = waypoint_xy - agent.pos[:2]
                    desired_mj_yaw = math.degrees(math.atan2(delta[1], delta[0])) % 360.0
                    cur_mj_yaw = _thor_to_mj_yaw(agent.thor_yaw_deg)
                    diff = (desired_mj_yaw - cur_mj_yaw + 180.0) % 360.0 - 180.0
                    if abs(diff) > max(15.0, self.rotate_step_degrees * 0.6):
                        action_return = "RotateLeft" if diff > 0 else "RotateRight"
                    else:
                        action_return = "MoveAhead"
        elif action_name == "GetMapViewCameraProperties":
            cx, cy = float(self.model.stat.center[0]), float(self.model.stat.center[1])
            extent = max(4.0, float(self.model.stat.extent) * 0.75)
            action_return = {
                "position": {"x": cx, "y": extent, "z": cy},
                "rotation": {"x": 90.0, "y": 0.0, "z": 0.0},
                "fieldOfView": float(self.model.vis.global_.fovy),
                "orthographic": False,
            }
        elif action_name == "AddThirdPartyCamera":
            self._third_party_cameras.append(dict(params))
        elif action_name == "PickupObject":
            if agent.held_object_id is not None:
                success, error_msg = False, f"Already holding '{agent.held_object_id}'."
            else:
                obj, err = self._find_target_object(
                    agent, params.get("objectId"), require_pickupable=True, force_action=force_action
                )
                if obj is None:
                    success, error_msg = False, err
                elif obj.is_static or obj.free_qpos_adr is None:
                    success, error_msg = False, f"Object '{obj.object_id}' is not pickupable."
                else:
                    agent.held_object_id = obj.object_id
                    agent.hand_offset[:] = [0.55, 0.0, -0.20]
        elif action_name in ("DropHandObject", "PutObject", "ThrowObject"):
            if agent.held_object_id is None:
                success, error_msg = False, "Not holding any object."
            else:
                obj = self._objects[agent.held_object_id]
                if action_name == "PutObject" and params.get("objectId") in self._objects:
                    rec = self._objects[params["objectId"]]
                    rec_pos = self.data.xpos[rec.root_body_id].copy()
                    if obj.free_qpos_adr is not None:
                        self.data.qpos[obj.free_qpos_adr : obj.free_qpos_adr + 3] = rec_pos + np.array(
                            [0.0, 0.0, 0.25]
                        )
                elif action_name == "ThrowObject" and obj.free_dof_adr is not None:
                    mag = float(params.get("moveMagnitude", 5.0))
                    vel = self._forward_vec(agent, include_pitch=True) * max(1.0, mag * 0.6)
                    self.data.qvel[obj.free_dof_adr : obj.free_dof_adr + 3] = vel
                agent.held_object_id = None
        elif action_name in (
            "MoveHeldObjectAhead",
            "MoveHeldObjectBack",
            "MoveHeldObjectLeft",
            "MoveHeldObjectRight",
            "MoveHeldObjectUp",
            "MoveHeldObjectDown",
        ):
            if agent.held_object_id is None:
                success, error_msg = False, "Not holding any object."
            else:
                mag = float(params.get("moveMagnitude", 0.1))
                delta_map = {
                    "MoveHeldObjectAhead": np.array([mag, 0.0, 0.0]),
                    "MoveHeldObjectBack": np.array([-mag, 0.0, 0.0]),
                    "MoveHeldObjectRight": np.array([0.0, mag, 0.0]),
                    "MoveHeldObjectLeft": np.array([0.0, -mag, 0.0]),
                    "MoveHeldObjectUp": np.array([0.0, 0.0, mag]),
                    "MoveHeldObjectDown": np.array([0.0, 0.0, -mag]),
                }
                agent.hand_offset = np.clip(
                    agent.hand_offset + delta_map[action_name],
                    [0.2, -0.5, -0.6],
                    [1.2, 0.5, 0.5],
                )
        elif action_name in ("OpenObject", "CloseObject"):
            obj, err = self._find_target_object(
                agent, params.get("objectId"), require_openable=True, force_action=force_action
            )
            if obj is None:
                success, error_msg = False, err
            elif not obj.joint_ids:
                success, error_msg = False, f"Object '{obj.object_id}' is not openable."
            else:
                target_openness = (
                    float(params.get("openness", 1.0)) if action_name == "OpenObject" else 0.0
                )
                target_openness = max(0.0, min(1.0, target_openness))
                for jid in obj.joint_ids:
                    jmin, jmax = self.model.jnt_range[jid]
                    closed_val = 0.0 if jmin <= 0.0 <= jmax else jmin
                    open_val = jmax if abs(jmax - closed_val) >= abs(jmin - closed_val) else jmin
                    qadr = self.model.jnt_qposadr[jid]
                    self.data.qpos[qadr] = closed_val + target_openness * (open_val - closed_val)
                obj.openness = target_openness
                obj.is_open = target_openness > 0.05
        elif action_name in ("ToggleObjectOn", "ToggleObjectOff"):
            obj, err = self._find_target_object(
                agent, params.get("objectId"), force_action=force_action
            )
            if obj is None:
                success, error_msg = False, err
            elif not force_action and obj.category not in TOGGLEABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not toggleable."
            else:
                obj.is_toggled = action_name == "ToggleObjectOn"
        elif action_name == "BreakObject":
            obj, err = self._find_target_object(
                agent, params.get("objectId"), force_action=force_action
            )
            if obj is None:
                success, error_msg = False, err
            elif not force_action and obj.category not in BREAKABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not breakable."
            else:
                obj.is_broken = True
        elif action_name == "SliceObject":
            obj, err = self._find_target_object(
                agent, params.get("objectId"), force_action=force_action
            )
            if obj is None:
                success, error_msg = False, err
            elif not force_action and obj.category not in SLICEABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not sliceable."
            else:
                obj.is_sliced = True
        elif action_name in ("DirtyObject", "CleanObject"):
            obj, err = self._find_target_object(
                agent, params.get("objectId"), force_action=force_action
            )
            if obj is None:
                success, error_msg = False, err
            else:
                obj.is_dirty = action_name == "DirtyObject"
        elif action_name == "CookObject":
            obj, err = self._find_target_object(
                agent, params.get("objectId"), force_action=force_action
            )
            if obj is None:
                success, error_msg = False, err
            elif not force_action and obj.category not in COOKABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not cookable."
            else:
                obj.is_cooked = True
        elif action_name in ("FillObjectWithLiquid", "EmptyLiquidFromObject"):
            obj, err = self._find_target_object(
                agent, params.get("objectId"), force_action=force_action
            )
            if obj is None:
                success, error_msg = False, err
            else:
                obj.is_filled = action_name == "FillObjectWithLiquid"
        elif action_name == "GetReachablePositions":
            action_return = self.get_reachable_positions()
        elif action_name == "GetInteractablePoses":
            obj_id = params.get("objectId")
            obj = self._objects.get(obj_id) if obj_id else None
            if obj is None:
                success, error_msg = False, f"Object '{obj_id}' not found."
            else:
                opos = self.data.xpos[obj.root_body_id][:2]
                poses = []
                for p in self.get_reachable_positions():
                    dx, dy = opos[0] - p["x"], opos[1] - p["z"]
                    if math.hypot(dx, dy) <= self.visibility_distance:
                        thor_yaw = math.degrees(math.atan2(dx, dy)) % 360.0
                        poses.append({
                            "x": p["x"],
                            "y": p["y"],
                            "z": p["z"],
                            "rotation": thor_yaw,
                            "horizon": 0.0,
                            "standing": True,
                        })
                action_return = poses
        elif action_name == "GetObjectInFrame":
            nx = float(params.get("x", 0.5))
            ny = float(params.get("y", 0.5))
            if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                success, error_msg = False, "Normalized coordinates (x, y) must be in [0, 1]."
            else:
                px = min(self.width - 1, max(0, int(nx * self.width)))
                py = min(self.height - 1, max(0, int(ny * self.height)))
                seg = self._render_raw_segmentation(agent)
                gid = int(seg[py, px, 0])
                if gid >= 0:
                    bid = int(self.model.geom_bodyid[gid])
                    action_return = self._body_to_obj_id.get(bid)
                if action_return is None:
                    success, error_msg = False, "No object at specified pixel."
        elif action_name == "PausePhysicsAutoSim":
            self._auto_sim = False
        elif action_name == "UnpausePhysicsAutoSim":
            self._auto_sim = True
        elif action_name == "AdvancePhysicsStep":
            steps = max(1, int(round(float(params.get("timeStep", 0.02)) / self.model.opt.timestep)))
            for _ in range(steps):
                mujoco.mj_step(self.model, self.data)
                self._update_held_objects()
        else:
            success = False
            error_msg = f"Unsupported action: {action_name}"

        self._update_held_objects()
        self._sync_agent_mocap_poses()
        is_query_action = action_name in (
            "ObjectNavExpertAction",
            "GetReachablePositions",
            "GetInteractablePoses",
            "GetMapViewCameraProperties",
            "GetObjectInFrame",
        )
        if is_query_action and self.last_event is not None:
            # Query-only actions do not advance physics or alter scene visuals.
            self.last_event.metadata["lastAction"] = action_name
            self.last_event.metadata["lastActionSuccess"] = success
            self.last_event.metadata["errorMessage"] = error_msg
            self.last_event.metadata["actionReturn"] = action_return
            return self.last_event

        if self._auto_sim and self.physics_steps > 0 and action_name != "AdvancePhysicsStep":
            for _ in range(self.physics_steps):
                mujoco.mj_step(self.model, self.data)
                self._update_held_objects()
        else:
            mujoco.mj_forward(self.model, self.data)

        self.last_event = self._build_multi_event(
            action_name, success, error_msg, action_return, active_agent=agent_id
        )
        return self.last_event

    def _build_camera(self, agent: _AgentState) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        fwd = self._forward_vec(agent, include_pitch=True)
        dist = 0.01
        cam.lookat[:] = agent.pos + fwd * dist
        cam.distance = dist
        cam.azimuth = _thor_to_mj_yaw(agent.thor_yaw_deg)
        cam.elevation = -agent.thor_horizon_deg
        return cam

    def _get_renderers(self) -> tuple[mujoco.Renderer, mujoco.Renderer | None, mujoco.Renderer]:
        tid = threading.get_ident()
        if tid not in self._renderers_by_thread:
            rgb_r = mujoco.Renderer(self.model, height=self.height, width=self.width)
            depth_r: mujoco.Renderer | None = None
            if self.render_depth:
                depth_r = mujoco.Renderer(self.model, height=self.height, width=self.width)
                depth_r.enable_depth_rendering()
            seg_r = mujoco.Renderer(self.model, height=self.height, width=self.width)
            seg_r.enable_segmentation_rendering()
            self._renderers_by_thread[tid] = (rgb_r, depth_r, seg_r)
        return self._renderers_by_thread[tid]

    def _render_raw_segmentation(self, agent: _AgentState) -> np.ndarray:
        _, _, seg_r = self._get_renderers()
        cam = self._build_camera(agent)
        seg_r.update_scene(self.data, camera=cam)
        return seg_r.render()

    def _render_third_party_frames(self) -> list[np.ndarray]:
        if not self._third_party_cameras:
            return []
        rgb_r, _, _ = self._get_renderers()
        frames: list[np.ndarray] = []
        ceiling_ids = [
            i
            for i in range(self.model.ngeom)
            if "ceiling" in self.model.body(self.model.geom_bodyid[i]).name.lower()
        ]
        saved_rgba = self.model.geom_rgba[ceiling_ids].copy() if ceiling_ids else None
        if ceiling_ids:
            self.model.geom_rgba[ceiling_ids, 3] = 0.0
        try:
            for cam_cfg in self._third_party_cameras:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                pos = cam_cfg.get("position")
                if pos is not None:
                    cam.lookat[:] = [float(pos["x"]), float(pos["z"]), 0.5]
                    cam.distance = max(2.0, float(pos.get("y", 5.0)))
                else:
                    cam.lookat[:] = [float(self.model.stat.center[0]), float(self.model.stat.center[1]), 0.5]
                    cam.distance = max(4.0, float(self.model.stat.extent) * 0.75)
                cam.azimuth = -90.0
                cam.elevation = -89.9
                rgb_r.update_scene(self.data, camera=cam)
                frames.append(rgb_r.render().copy())
        finally:
            if ceiling_ids and saved_rgba is not None:
                self.model.geom_rgba[ceiling_ids] = saved_rgba
        return frames

    def _build_single_event(
        self,
        agent_idx: int,
        agent: _AgentState,
        action_name: str,
        success: bool,
        error_msg: str,
        action_return: Any,
        third_party_frames: list[np.ndarray],
    ) -> Event:
        rgb_r, depth_r, _ = self._get_renderers()
        cam = self._build_camera(agent)

        # Hide only this agent's own 3D body from its own first-person camera
        own_gids = self._agent_geom_ids[agent_idx] if agent_idx < len(self._agent_geom_ids) else []
        saved_rgba = self.model.geom_rgba[own_gids].copy() if own_gids else None
        if own_gids:
            self.model.geom_rgba[own_gids, 3] = 0.0
        try:
            rgb_r.update_scene(self.data, camera=cam)
            rgb = rgb_r.render().copy()

            depth: np.ndarray | None = None
            if depth_r is not None:
                depth_r.update_scene(self.data, camera=cam)
                depth = depth_r.render().copy()

            seg_raw = self._render_raw_segmentation(agent)
        finally:
            if own_gids and saved_rgba is not None:
                self.model.geom_rgba[own_gids] = saved_rgba
        geom_ids = seg_raw[:, :, 0]
        visible_obj_ids: set[str] = set()
        for gid in np.unique(geom_ids):
            if gid < 0:
                continue
            oid = self._body_to_obj_id.get(int(self.model.geom_bodyid[gid]))
            if oid is not None:
                visible_obj_ids.add(oid)

        seg_frame: np.ndarray | None = None
        detections_2d: dict[str, list[int]] | None = None
        color_to_oid: dict[tuple[int, int, int], str] = {}
        if self.render_segmentation:
            seg_frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            detections_2d = {}
            for oid in visible_obj_ids:
                obj = self._objects[oid]
                mask = np.zeros((self.height, self.width), dtype=bool)
                for gid in np.unique(geom_ids):
                    if gid >= 0 and self._body_to_obj_id.get(int(self.model.geom_bodyid[gid])) == oid:
                        mask |= geom_ids == gid
                if np.any(mask):
                    seg_frame[mask] = obj.color
                    color_to_oid[obj.color] = oid
                    ys, xs = np.where(mask)
                    detections_2d[oid] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

        objects_meta: list[dict[str, Any]] = []
        inventory: list[dict[str, Any]] = []

        for obj in self._objects.values():
            pos = self.data.xpos[obj.root_body_id]
            thor_pos = _mj_to_thor_pos(pos)
            dist = float(np.linalg.norm(pos - agent.pos))
            visible = (obj.object_id in visible_obj_ids) and (dist <= self.visibility_distance)
            is_held = obj.object_id == agent.held_object_id

            entry = {
                "objectId": obj.object_id,
                "name": obj.hash_name,
                "assetId": obj.asset_id,
                "objectType": obj.category,
                "position": thor_pos,
                "rotation": _mj_quat_to_thor_euler(self.data.xquat[obj.root_body_id]),
                "axisAlignedBoundingBox": {
                    "center": thor_pos,
                    "size": {"x": 0.3, "y": 0.3, "z": 0.3},
                },
                "distance": dist,
                "visible": visible,
                "pickupable": not obj.is_static and obj.free_qpos_adr is not None,
                "isPickedUp": is_held,
                "receptacle": obj.category in RECEPTACLE_CATEGORIES,
                "openable": len(obj.joint_ids) > 0,
                "isOpen": obj.is_open,
                "openness": obj.openness,
                "toggleable": obj.category in TOGGLEABLE_CATEGORIES,
                "isToggled": obj.is_toggled,
                "breakable": obj.category in BREAKABLE_CATEGORIES,
                "isBroken": obj.is_broken,
                "sliceable": obj.category in SLICEABLE_CATEGORIES,
                "isSliced": obj.is_sliced,
                "dirtyable": True,
                "isDirty": obj.is_dirty,
                "cookable": obj.category in COOKABLE_CATEGORIES,
                "isCooked": obj.is_cooked,
                "isFilledWithLiquid": obj.is_filled,
                "isStatic": obj.is_static,
            }
            objects_meta.append(entry)
            if is_held:
                inventory.append(entry)

        metadata: dict[str, Any] = {
            "lastAction": action_name,
            "lastActionSuccess": success,
            "errorMessage": error_msg,
            "actionReturn": action_return,
            "sceneName": self.scene_name,
            "screenWidth": self.width,
            "screenHeight": self.height,
            "fov": self.field_of_view,
            "agent": {
                "position": _mj_to_thor_pos(agent.pos),
                "rotation": {"x": 0.0, "y": float(agent.thor_yaw_deg), "z": 0.0},
                "cameraHorizon": float(agent.thor_horizon_deg),
                "isStanding": agent.is_standing,
            },
            "objects": objects_meta,
            "inventoryObjects": inventory,
        }
        return Event(
            metadata=metadata,
            frame=rgb,
            depth_frame=depth,
            instance_segmentation_frame=seg_frame,
            instance_detections2D=detections_2d,
            color_to_object_id=color_to_oid,
            third_party_camera_frames=third_party_frames,
        )

    def _build_multi_event(
        self,
        action_name: str,
        success: bool,
        error_msg: str,
        action_return: Any = None,
        active_agent: int = 0,
    ) -> Event:
        tp_frames = self._render_third_party_frames()
        per_agent = [
            self._build_single_event(
                idx,
                ag,
                action_name,
                success,
                error_msg,
                action_return if idx == active_agent else None,
                tp_frames,
            )
            for idx, ag in enumerate(self._agents)
        ]
        primary = per_agent[active_agent] if 0 <= active_agent < len(per_agent) else per_agent[0]
        primary.events = per_agent
        return primary

    def stop(self) -> None:
        """Release MuJoCo rendering resources."""
        for rgb_r, depth_r, seg_r in self._renderers_by_thread.values():
            for r in (rgb_r, depth_r, seg_r):
                if r is not None:
                    try:
                        r.close()
                    except Exception:
                        pass
        self._renderers_by_thread.clear()

    def __enter__(self) -> Controller:
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
