"""Custom AI2-THOR compatible Controller and Event backed by MuJoCo + MolmoSpaces assets."""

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


def list_scenes(assets_dir: str | Path | None = None) -> list[str]:
    """Return sorted list of available iTHOR scene names (e.g. 'FloorPlan1')."""
    scenes_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
    if not scenes_dir.is_dir():
        return []
    return sorted(p.name.replace("_physics.xml", "") for p in scenes_dir.glob("*_physics.xml"))


@dataclass
class Event:
    """AI2-THOR-compatible step result."""

    metadata: dict[str, Any]
    frame: np.ndarray
    depth_frame: np.ndarray | None = None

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


@dataclass
class _SceneObject:
    hash_name: str
    object_id: str
    asset_id: str
    category: str
    is_static: bool
    root_body_id: int
    free_qpos_adr: int | None
    joint_ids: list[int] = field(default_factory=list)
    is_open: bool = False
    openness: float = 0.0


class Controller:
    """Self-contained AI2-THOR-style Controller using MuJoCo and MolmoSpaces iTHOR MJCF scenes."""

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
        assets_dir: str | Path | None = None,
        physics_steps_per_action: int = 10,
        agent_eye_height: float = 1.55,
    ) -> None:
        self.scenes_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
        self.width = width
        self.height = height
        self.field_of_view = fieldOfView
        self.grid_size = gridSize
        self.rotate_step_degrees = rotateStepDegrees
        self.visibility_distance = visibilityDistance
        self.render_depth = renderDepthImage
        self.physics_steps = physics_steps_per_action
        self.agent_eye_height = agent_eye_height

        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self._renderer: mujoco.Renderer | None = None
        self._depth_renderer: mujoco.Renderer | None = None
        self._objects: dict[str, _SceneObject] = {}
        self._held_object_id: str | None = None

        # Agent state in MuJoCo Z-up world coordinates
        self._agent_pos = np.array([0.0, 0.0, self.agent_eye_height], dtype=np.float64)
        self._agent_yaw_deg = 0.0  # 0 = +X, 90 = +Y
        self._agent_pitch_deg = 0.0  # positive = look up, negative = look down

        self.scene_name = scene
        self.last_event = self.reset(scene)

    def _resolve_scene_files(self, scene: str) -> tuple[Path, Path]:
        name = scene[:-4] if scene.endswith(".xml") else scene
        if not name.endswith("_physics"):
            name = f"{name}_physics"
        xml_path = self.scenes_dir / f"{name}.xml"
        meta_path = self.scenes_dir / f"{name}_metadata.json"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Scene XML not found: {xml_path}")
        return xml_path, meta_path

    def reset(self, scene: str | None = None) -> Event:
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

        self._load_objects(meta_path)
        self._held_object_id = None
        self._agent_yaw_deg = 0.0
        self._agent_pitch_deg = 0.0

        # Place agent at a valid reachable position near scene center
        reachable = self.get_reachable_positions()
        if reachable:
            center = self.model.stat.center[:2]
            best = min(
                reachable,
                key=lambda p: (p["x"] - center[0]) ** 2 + (p["y"] - center[1]) ** 2,
            )
            self._agent_pos[:] = [best["x"], best["y"], self.agent_eye_height]
        else:
            self._agent_pos[:] = [
                float(self.model.stat.center[0]),
                float(self.model.stat.center[1]),
                self.agent_eye_height,
            ]

        self.last_event = self._build_event("Initialize", True, "")
        return self.last_event

    def _load_objects(self, meta_path: Path) -> None:
        self._objects.clear()
        if not meta_path.is_file():
            return
        with open(meta_path, "r") as f:
            raw = json.load(f)

        for hash_name, info in raw.get("objects", {}).items():
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, hash_name)
            if body_id < 0:
                continue

            free_qpos_adr: int | None = None
            jnt_num = self.model.body_jntnum[body_id]
            jnt_adr = self.model.body_jntadr[body_id]
            for j in range(jnt_adr, jnt_adr + jnt_num):
                if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    free_qpos_adr = int(self.model.jnt_qposadr[j])
                    break

            joint_ids: list[int] = []
            for j_name in info.get("name_map", {}).get("joints", {}):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j_name)
                if jid >= 0 and self.model.jnt_type[jid] in (
                    mujoco.mjtJoint.mjJNT_HINGE,
                    mujoco.mjtJoint.mjJNT_SLIDE,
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
                free_qpos_adr=free_qpos_adr,
                joint_ids=joint_ids,
            )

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
        """Check whether a standing cylinder around *xy* is free of obstacles and has floor."""
        # Verify floor exists below xy
        floor_hit = mujoco.mj_ray(
            self.model,
            self.data,
            np.array([xy[0], xy[1], 1.0], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            None,
            1,
            -1,
            np.zeros(1, dtype=np.int32),
        )
        if floor_hit < 0 or floor_hit > 1.3:
            return False

        # Cast horizontal rays at knee & waist height in 8 directions
        geomid_out = np.zeros(1, dtype=np.int32)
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

        positions: list[dict[str, float]] = []
        x = math.ceil(min_x / step) * step
        while x <= max_x:
            y = math.ceil(min_y / step) * step
            while y <= max_y:
                if self._is_position_free(np.array([x, y], dtype=np.float64)):
                    positions.append({"x": round(x, 3), "y": round(y, 3), "z": self.agent_eye_height})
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
        hand_pos = self._agent_pos + self._forward_vec(include_pitch=True) * 0.55 + np.array([0.0, 0.0, -0.2])
        adr = obj.free_qpos_adr
        self.data.qpos[adr : adr + 3] = hand_pos
        self.data.qvel[self.model.jnt_dofadr[self.model.body_jntadr[obj.root_body_id]] : self.model.jnt_dofadr[self.model.body_jntadr[obj.root_body_id]] + 6] = 0.0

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
            if dist > self.visibility_distance + 0.5:
                return None, f"Object '{object_id}' is too far ({dist:.2f}m)."
            return obj, ""

        # Auto-select nearest matching object in front of agent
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

        if action_name in ("Pass", "Initialize"):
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
        elif action_name == "Teleport":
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
        elif action_name in ("DropHandObject", "PutObject"):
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
                self._held_object_id = None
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
        elif action_name == "GetReachablePositions":
            positions = self.get_reachable_positions()
            ev = self._build_event(action_name, True, "")
            ev.metadata["actionReturn"] = positions
            self.last_event = ev
            return ev
        else:
            success = False
            error_msg = f"Unsupported action: {action_name}"

        self._update_held_object_pose()
        if self.physics_steps > 0:
            for _ in range(self.physics_steps):
                mujoco.mj_step(self.model, self.data)
                self._update_held_object_pose()
        else:
            mujoco.mj_forward(self.model, self.data)

        self.last_event = self._build_event(action_name, success, error_msg)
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

    def _build_event(self, action_name: str, success: bool, error_msg: str) -> Event:
        assert self._renderer is not None
        cam = self._build_camera()
        self._renderer.update_scene(self.data, camera=cam)
        rgb = self._renderer.render().copy()

        depth: np.ndarray | None = None
        if self._depth_renderer is not None:
            self._depth_renderer.update_scene(self.data, camera=cam)
            depth = self._depth_renderer.render().copy()

        fwd = self._forward_vec(include_pitch=True)
        objects_meta: list[dict[str, Any]] = []
        inventory: list[dict[str, Any]] = []

        for obj in self._objects.values():
            pos = self.data.xpos[obj.root_body_id]
            rel = pos - self._agent_pos
            dist = float(np.linalg.norm(rel))
            cos_ang = float(np.dot(rel / max(dist, 1e-6), fwd))
            visible = dist <= self.visibility_distance and cos_ang > 0.5
            is_held = obj.object_id == self._held_object_id

            entry = {
                "objectId": obj.object_id,
                "name": obj.hash_name,
                "assetId": obj.asset_id,
                "objectType": obj.category,
                "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
                "distance": dist,
                "visible": visible,
                "pickupable": not obj.is_static and obj.free_qpos_adr is not None,
                "isPickedUp": is_held,
                "openable": len(obj.joint_ids) > 0,
                "isOpen": obj.is_open,
                "openness": obj.openness,
                "isStatic": obj.is_static,
            }
            objects_meta.append(entry)
            if is_held:
                inventory.append(entry)

        metadata = {
            "lastAction": action_name,
            "lastActionSuccess": success,
            "errorMessage": error_msg,
            "sceneName": self.scene_name,
            "agent": {
                "position": {
                    "x": float(self._agent_pos[0]),
                    "y": float(self._agent_pos[1]),
                    "z": float(self._agent_pos[2]),
                },
                "rotation": {"x": 0.0, "y": float(self._agent_yaw_deg), "z": 0.0},
                "cameraHorizon": float(self._agent_pitch_deg),
                "isStanding": True,
            },
            "objects": objects_meta,
            "inventoryObjects": inventory,
        }
        return Event(metadata=metadata, frame=rgb, depth_frame=depth)

    def stop(self) -> None:
        """Release MuJoCo rendering resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._depth_renderer is not None:
            self._depth_renderer.close()
            self._depth_renderer = None

    def __enter__(self) -> Controller:
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
