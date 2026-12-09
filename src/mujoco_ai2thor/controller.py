"""AI2-THOR compatible Controller and Event backed by MuJoCo + MolmoSpaces MJCF assets."""

from __future__ import annotations

import os

# Enable headless EGL rendering automatically when no X11 display is present.
if not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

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


@dataclass
class Event:
    """AI2-THOR-compatible step result."""

    metadata: dict[str, Any]
    frame: np.ndarray
    depth_frame: np.ndarray | None = None
    instance_segmentation_frame: np.ndarray | None = None
    instance_detections2D: dict[str, list[int]] | None = None
    color_to_object_id: dict[tuple[int, int, int], str] = field(default_factory=dict)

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
        self.physics_steps = physics_steps_per_action
        self.standing_eye_height = agent_eye_height
        self.crouch_eye_height = max(0.75, agent_eye_height - 0.55)
        self._is_standing = True
        self._auto_sim = True

        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self._renderer: mujoco.Renderer | None = None
        self._depth_renderer: mujoco.Renderer | None = None
        self._seg_renderer: mujoco.Renderer | None = None
        self._objects: dict[str, _SceneObject] = {}
        self._body_to_obj_id: dict[int, str] = {}
        self._held_object_id: str | None = None
        self._hand_offset = np.array([0.55, 0.0, -0.20], dtype=np.float64)
        self._hand_rot_deg = np.zeros(3, dtype=np.float64)

        # Agent state in MuJoCo Z-up world coordinates
        self._agent_pos = np.array([0.0, 0.0, self.standing_eye_height], dtype=np.float64)
        self._agent_yaw_deg = 0.0
        self._agent_pitch_deg = 0.0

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

    def reset(self, scene: str | None = None, **kwargs: Any) -> Event:
        """Load or reset *scene* and place the agent at a collision-free starting pose."""
        if scene is not None:
            self.scene_name = scene

        self.stop()
        xml_path, meta_path = self._resolve_scene_files(self.scene_name)

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.vis.global_.fovy = self.field_of_view
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        if self.render_depth:
            self._depth_renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            self._depth_renderer.enable_depth_rendering()
        # Always initialize segmentation renderer for accurate visibility & optional masks
        self._seg_renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self._seg_renderer.enable_segmentation_rendering()

        self._load_objects(meta_path)
        self._held_object_id = None
        self._is_standing = True
        self._agent_yaw_deg = 0.0
        self._agent_pitch_deg = 0.0

        reachable = self.get_reachable_positions()
        if reachable:
            center = self.model.stat.center[:2]
            best = min(
                reachable,
                key=lambda p: (p["x"] - center[0]) ** 2 + (p["y"] - center[1]) ** 2,
            )
            self._agent_pos[:] = [best["x"], best["y"], self.standing_eye_height]
        else:
            self._agent_pos[:] = [
                float(self.model.stat.center[0]),
                float(self.model.stat.center[1]),
                self.standing_eye_height,
            ]

        self.last_event = self._build_event("Initialize", True, "")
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

    def _forward_vec(self, include_pitch: bool = False) -> np.ndarray:
        yaw = math.radians(self._agent_yaw_deg)
        pitch = math.radians(self._agent_pitch_deg) if include_pitch else 0.0
        cp = math.cos(pitch)
        return np.array(
            [cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch)],
            dtype=np.float64,
        )

    def _right_vec(self) -> np.ndarray:
        yaw = math.radians(self._agent_yaw_deg)
        return np.array([math.sin(yaw), -math.cos(yaw), 0.0], dtype=np.float64)

    def _is_position_free(self, xy: np.ndarray, radius: float = 0.22) -> bool:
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
        """Sample collision-free floor positions on a regular grid."""
        step = grid_size or self.grid_size
        xs = self.data.geom_xpos[:, 0]
        ys = self.data.geom_xpos[:, 1]
        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())

        z_eye = self.standing_eye_height if self._is_standing else self.crouch_eye_height
        positions: list[dict[str, float]] = []
        x = math.ceil(min_x / step) * step
        while x <= max_x:
            y = math.ceil(min_y / step) * step
            while y <= max_y:
                if self._is_position_free(np.array([x, y], dtype=np.float64)):
                    positions.append({"x": round(x, 3), "y": round(y, 3), "z": z_eye})
                y += step
            x += step
        return positions

    def _move(self, delta_xy: np.ndarray) -> tuple[bool, str]:
        dist = float(np.linalg.norm(delta_xy))
        if dist < 1e-6:
            return True, ""

        steps = max(1, int(math.ceil(dist / 0.1)))
        cur = self._agent_pos[:2].copy()
        inc = delta_xy / steps
        for _ in range(steps):
            nxt = cur + inc
            if not self._is_position_free(nxt):
                return False, "Blocked by obstacle or out of floor bounds."
            cur = nxt

        self._agent_pos[0] = float(cur[0])
        self._agent_pos[1] = float(cur[1])
        return True, ""

    def _update_held_object_pose(self) -> None:
        if self._held_object_id is None:
            return
        obj = self._objects.get(self._held_object_id)
        if obj is None or obj.free_qpos_adr is None:
            return
        fwd = self._forward_vec(include_pitch=True)
        right = self._right_vec()
        up = np.cross(right, fwd)
        hand_pos = (
            self._agent_pos
            + fwd * self._hand_offset[0]
            + right * self._hand_offset[1]
            + up * self._hand_offset[2]
        )
        adr = obj.free_qpos_adr
        self.data.qpos[adr : adr + 3] = hand_pos
        if obj.free_dof_adr is not None:
            self.data.qvel[obj.free_dof_adr : obj.free_dof_adr + 6] = 0.0

    def _find_target_object(
        self,
        object_id: str | None,
        require_pickupable: bool = False,
        require_openable: bool = False,
    ) -> tuple[_SceneObject | None, str]:
        if object_id is not None:
            obj = self._objects.get(object_id)
            if obj is None:
                return None, f"Object '{object_id}' not found."
            dist = float(np.linalg.norm(self.data.xpos[obj.root_body_id] - self._agent_pos))
            if dist > self.visibility_distance + 0.75:
                return None, f"Object '{object_id}' is too far ({dist:.2f}m)."
            return obj, ""

        fwd = self._forward_vec(include_pitch=True)
        best_obj: _SceneObject | None = None
        best_score = float("inf")
        for obj in self._objects.values():
            if require_pickupable and (obj.is_static or obj.free_qpos_adr is None):
                continue
            if require_openable and not obj.joint_ids:
                continue
            vec = self.data.xpos[obj.root_body_id] - self._agent_pos
            dist = float(np.linalg.norm(vec))
            if dist > self.visibility_distance or dist < 1e-4:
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

        success = True
        error_msg = ""
        action_return: Any = None

        if action_name in ("Pass", "Initialize", "Done"):
            pass
        elif action_name == "MoveAhead":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(self._forward_vec()[:2] * mag)
        elif action_name == "MoveBack":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(-self._forward_vec()[:2] * mag)
        elif action_name == "MoveRight":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(self._right_vec()[:2] * mag)
        elif action_name == "MoveLeft":
            mag = float(params.get("moveMagnitude", self.grid_size))
            success, error_msg = self._move(-self._right_vec()[:2] * mag)
        elif action_name == "RotateLeft":
            deg = float(params.get("degrees", self.rotate_step_degrees))
            self._agent_yaw_deg = (self._agent_yaw_deg + deg) % 360.0
        elif action_name == "RotateRight":
            deg = float(params.get("degrees", self.rotate_step_degrees))
            self._agent_yaw_deg = (self._agent_yaw_deg - deg) % 360.0
        elif action_name == "LookUp":
            deg = float(params.get("degrees", 30.0))
            self._agent_pitch_deg = min(60.0, self._agent_pitch_deg + deg)
        elif action_name == "LookDown":
            deg = float(params.get("degrees", 30.0))
            self._agent_pitch_deg = max(-60.0, self._agent_pitch_deg - deg)
        elif action_name == "Crouch":
            self._is_standing = False
            self._agent_pos[2] = self.crouch_eye_height
        elif action_name == "Stand":
            self._is_standing = True
            self._agent_pos[2] = self.standing_eye_height
        elif action_name in ("Teleport", "TeleportFull"):
            pos = params.get("position")
            if pos is not None:
                target_xy = np.array([float(pos["x"]), float(pos["y"])], dtype=np.float64)
                if self._is_position_free(target_xy, radius=0.18):
                    self._agent_pos[0] = float(target_xy[0])
                    self._agent_pos[1] = float(target_xy[1])
                    if "z" in pos:
                        self._agent_pos[2] = float(pos["z"])
                else:
                    success, error_msg = False, "Teleport target position is blocked."
            if success and "rotation" in params:
                rot = params["rotation"]
                self._agent_yaw_deg = float(rot["y"] if isinstance(rot, dict) else rot) % 360.0
            if success and "horizon" in params:
                self._agent_pitch_deg = max(-60.0, min(60.0, float(params["horizon"])))
            if success and "standing" in params:
                self._is_standing = bool(params["standing"])
                self._agent_pos[2] = (
                    self.standing_eye_height if self._is_standing else self.crouch_eye_height
                )
        elif action_name == "PickupObject":
            if self._held_object_id is not None:
                success, error_msg = False, f"Already holding '{self._held_object_id}'."
            else:
                obj, err = self._find_target_object(params.get("objectId"), require_pickupable=True)
                if obj is None:
                    success, error_msg = False, err
                elif obj.is_static or obj.free_qpos_adr is None:
                    success, error_msg = False, f"Object '{obj.object_id}' is not pickupable."
                else:
                    self._held_object_id = obj.object_id
                    self._hand_offset[:] = [0.55, 0.0, -0.20]
        elif action_name in ("DropHandObject", "PutObject", "ThrowObject"):
            if self._held_object_id is None:
                success, error_msg = False, "Not holding any object."
            else:
                obj = self._objects[self._held_object_id]
                if action_name == "PutObject" and params.get("objectId") in self._objects:
                    rec = self._objects[params["objectId"]]
                    rec_pos = self.data.xpos[rec.root_body_id].copy()
                    if obj.free_qpos_adr is not None:
                        self.data.qpos[obj.free_qpos_adr : obj.free_qpos_adr + 3] = rec_pos + np.array(
                            [0.0, 0.0, 0.25]
                        )
                elif action_name == "ThrowObject" and obj.free_dof_adr is not None:
                    mag = float(params.get("moveMagnitude", 5.0))
                    vel = self._forward_vec(include_pitch=True) * max(1.0, mag * 0.6)
                    self.data.qvel[obj.free_dof_adr : obj.free_dof_adr + 3] = vel
                self._held_object_id = None
        elif action_name in (
            "MoveHeldObjectAhead",
            "MoveHeldObjectBack",
            "MoveHeldObjectLeft",
            "MoveHeldObjectRight",
            "MoveHeldObjectUp",
            "MoveHeldObjectDown",
        ):
            if self._held_object_id is None:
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
                self._hand_offset = np.clip(
                    self._hand_offset + delta_map[action_name],
                    [0.2, -0.5, -0.6],
                    [1.2, 0.5, 0.5],
                )
        elif action_name in ("OpenObject", "CloseObject"):
            obj, err = self._find_target_object(params.get("objectId"), require_openable=True)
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
            obj, err = self._find_target_object(params.get("objectId"))
            if obj is None:
                success, error_msg = False, err
            elif obj.category not in TOGGLEABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not toggleable."
            else:
                obj.is_toggled = action_name == "ToggleObjectOn"
        elif action_name == "BreakObject":
            obj, err = self._find_target_object(params.get("objectId"))
            if obj is None:
                success, error_msg = False, err
            elif obj.category not in BREAKABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not breakable."
            else:
                obj.is_broken = True
        elif action_name == "SliceObject":
            obj, err = self._find_target_object(params.get("objectId"))
            if obj is None:
                success, error_msg = False, err
            elif obj.category not in SLICEABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not sliceable."
            else:
                obj.is_sliced = True
        elif action_name in ("DirtyObject", "CleanObject"):
            obj, err = self._find_target_object(params.get("objectId"))
            if obj is None:
                success, error_msg = False, err
            else:
                obj.is_dirty = action_name == "DirtyObject"
        elif action_name == "CookObject":
            obj, err = self._find_target_object(params.get("objectId"))
            if obj is None:
                success, error_msg = False, err
            elif obj.category not in COOKABLE_CATEGORIES:
                success, error_msg = False, f"Object '{obj.object_id}' is not cookable."
            else:
                obj.is_cooked = True
        elif action_name in ("FillObjectWithLiquid", "EmptyLiquidFromObject"):
            obj, err = self._find_target_object(params.get("objectId"))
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
                    dx, dy = opos[0] - p["x"], opos[1] - p["y"]
                    if math.hypot(dx, dy) <= self.visibility_distance:
                        yaw = math.degrees(math.atan2(dy, dx)) % 360.0
                        poses.append({
                            "x": p["x"],
                            "y": p["y"],
                            "z": p["z"],
                            "rotation": yaw,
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
                seg = self._render_raw_segmentation()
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
                self._update_held_object_pose()
        else:
            success = False
            error_msg = f"Unsupported action: {action_name}"

        self._update_held_object_pose()
        if self._auto_sim and self.physics_steps > 0 and action_name != "AdvancePhysicsStep":
            for _ in range(self.physics_steps):
                mujoco.mj_step(self.model, self.data)
                self._update_held_object_pose()
        else:
            mujoco.mj_forward(self.model, self.data)

        self.last_event = self._build_event(action_name, success, error_msg, action_return)
        return self.last_event

    def _build_camera(self) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        fwd = self._forward_vec(include_pitch=True)
        dist = 0.01
        cam.lookat[:] = self._agent_pos + fwd * dist
        cam.distance = dist
        cam.azimuth = self._agent_yaw_deg
        cam.elevation = self._agent_pitch_deg
        return cam

    def _render_raw_segmentation(self) -> np.ndarray:
        assert self._seg_renderer is not None
        cam = self._build_camera()
        self._seg_renderer.update_scene(self.data, camera=cam)
        return self._seg_renderer.render()

    def _build_event(
        self,
        action_name: str,
        success: bool,
        error_msg: str,
        action_return: Any = None,
    ) -> Event:
        assert self._renderer is not None
        cam = self._build_camera()
        self._renderer.update_scene(self.data, camera=cam)
        rgb = self._renderer.render().copy()

        depth: np.ndarray | None = None
        if self._depth_renderer is not None:
            self._depth_renderer.update_scene(self.data, camera=cam)
            depth = self._depth_renderer.render().copy()

        seg_raw = self._render_raw_segmentation()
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
            dist = float(np.linalg.norm(pos - self._agent_pos))
            visible = (obj.object_id in visible_obj_ids) and (dist <= self.visibility_distance)
            is_held = obj.object_id == self._held_object_id

            entry = {
                "objectId": obj.object_id,
                "name": obj.hash_name,
                "assetId": obj.asset_id,
                "objectType": obj.category,
                "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
                "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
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
                "position": {
                    "x": float(self._agent_pos[0]),
                    "y": float(self._agent_pos[1]),
                    "z": float(self._agent_pos[2]),
                },
                "rotation": {"x": 0.0, "y": float(self._agent_yaw_deg), "z": 0.0},
                "cameraHorizon": float(self._agent_pitch_deg),
                "isStanding": self._is_standing,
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
        )

    def stop(self) -> None:
        """Release MuJoCo rendering resources."""
        for attr in ("_renderer", "_depth_renderer", "_seg_renderer"):
            r = getattr(self, attr, None)
            if r is not None:
                r.close()
                setattr(self, attr, None)

    def __enter__(self) -> Controller:
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
