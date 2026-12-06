"""AI2-THOR-compatible Controller backed by MuJoCo physics and rendering."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from mujoco_ai2thor.assets import ASSET_CATALOG, build_asset_geoms
from mujoco_ai2thor.event import Event
from mujoco_ai2thor.scenes import ObjectSpec, SceneSpec, build_scene, ithor_scenes
from mujoco_ai2thor.video import combine_side_by_side, save_video


@dataclass
class _AgentState:
    """Per-agent state for single-agent and multi-agent (SMART-LLM) execution."""

    xy: np.ndarray
    yaw: float = 0.0
    horizon: float = 0.0
    is_standing: bool = True
    held_object_id: Optional[str] = None
from mujoco_ai2thor.utils import (
    ai2thor_to_mujoco_pos,
    camera_mat_mujoco,
    camera_vectors_mujoco,
    mujoco_to_ai2thor_pos,
    normalize_angle_deg,
    quat_to_ai2thor_euler,
)


class Controller:
    """Drop-in style AI2-THOR Controller powered by MuJoCo."""

    STANDING_EYE_HEIGHT = 0.90
    CROUCHING_EYE_HEIGHT = 0.55
    AGENT_RADIUS = 0.20

    def __init__(
        self,
        scene: str = "FloorPlan1",
        width: int = 300,
        height: int = 300,
        fieldOfView: float = 90.0,
        gridSize: float = 0.25,
        rotateStepDegrees: float = 90.0,
        visibilityDistance: float = 1.5,
        renderImage: bool = True,
        renderDepthImage: bool = False,
        renderInstanceSegmentation: bool = False,
        continuousMode: bool = False,
        physicsStepCount: int = 20,
        fastActionEmit: bool = True,
        agentMode: str = "default",
        agentCount: int = 1,
        **kwargs: Any,
    ) -> None:
        self.scene_name: str = scene
        self.width: int = int(width)
        self.height: int = int(height)
        self.fieldOfView: float = float(fieldOfView)
        self.gridSize: float = float(gridSize)
        self.rotateStepDegrees: float = float(rotateStepDegrees)
        self.visibilityDistance: float = float(visibilityDistance)
        self.renderImage: bool = bool(renderImage)
        self.renderDepthImage: bool = bool(renderDepthImage)
        self.renderInstanceSegmentation: bool = bool(renderInstanceSegmentation)
        self.continuousMode: bool = bool(continuousMode)
        self.physicsStepCount: int = int(physicsStepCount)
        self.fastActionEmit: bool = bool(fastActionEmit)
        self.agentMode: str = str(agentMode).lower()
        self.agentCount: int = max(1, int(agentCount))
        self._extra_kwargs = kwargs

        self._scene_spec: SceneSpec
        self._model: mujoco.MjModel
        self._data: mujoco.MjData
        self._renderer: Optional[mujoco.Renderer] = None
        self._stopped: bool = False

        # Per-agent state (supports single-agent and multi-agent SMART-LLM workflows)
        self._agents: List[_AgentState] = []
        self._active_agent_id: int = 0
        self._openness_states: Dict[str, float] = {}
        self._toggled_states: Dict[str, bool] = {}
        self._sliced_states: Dict[str, bool] = {}
        self._cooked_states: Dict[str, bool] = {}
        self._broken_states: Dict[str, bool] = {}
        self._dirty_states: Dict[str, bool] = {}
        self._filled_states: Dict[str, Optional[str]] = {}
        self._parent_receptacle: Dict[str, Optional[str]] = {}
        self._geom_to_object_id: Dict[int, str] = {}
        self._object_colors: Dict[str, Tuple[int, int, int]] = {}
        self._mocap_cam_id: int = -1
        self._robot_mocap_ids: List[int] = []
        self._tp_cam_mocap_id: int = -1
        self._ee_site_ids: List[int] = []
        self._third_party_active: bool = False
        self._recording: bool = False
        self._record_stride: int = 5
        self._recorded_fpv: List[np.ndarray] = []
        self._recorded_3pv: List[np.ndarray] = []

        self.last_event: Event
        self._load_scene(scene)
        self.last_event = self._render_and_build_event(
            last_action="Initialize",
            success=True,
            error_message="",
        )

    def __enter__(self) -> "Controller":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    @staticmethod
    def ithor_scenes(
        include_kitchens: bool = True,
        include_living_rooms: bool = True,
        include_bedrooms: bool = True,
        include_bathrooms: bool = True,
    ) -> List[str]:
        """Return all 120 standard iTHOR scene names (matches ai2thor.controller.Controller.ithor_scenes)."""
        return ithor_scenes(
            include_kitchens=include_kitchens,
            include_living_rooms=include_living_rooms,
            include_bedrooms=include_bedrooms,
            include_bathrooms=include_bathrooms,
        )

    def _load_scene(self, scene: str) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

        self.scene_name = scene
        self._scene_spec = build_scene(scene, agent_count=self.agentCount)
        self._model = mujoco.MjModel.from_xml_string(self._scene_spec.xml)
        self._data = mujoco.MjData(self._model)

        cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "agent_camera")
        if cam_id >= 0:
            self._model.cam_fovy[cam_id] = self.fieldOfView

        cam_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "agent_cam_body")
        self._mocap_cam_id = int(self._model.body_mocapid[cam_body_id]) if cam_body_id >= 0 else -1

        self._robot_mocap_ids = []
        self._ee_site_ids = []
        for r_idx in range(self.agentCount):
            bname = "robot_base" if r_idx == 0 else f"robot_base_{r_idx}"
            sname = "robot_ee_site" if r_idx == 0 else f"robot_ee_site_{r_idx}"
            rbid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, bname)
            self._robot_mocap_ids.append(int(self._model.body_mocapid[rbid]) if rbid >= 0 else -1)
            self._ee_site_ids.append(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, sname))

        tp_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "third_party_cam_body")
        self._tp_cam_mocap_id = int(self._model.body_mocapid[tp_body_id]) if tp_body_id >= 0 else -1
        self._third_party_active = False

        if self.renderImage or self.renderDepthImage or self.renderInstanceSegmentation:
            self._renderer = mujoco.Renderer(self._model, height=self.height, width=self.width)

        sx, sy, _ = self._scene_spec.agent_start_pos
        self._init_agents(self.agentCount, sx, sy)

        self._openness_states = {}
        self._toggled_states = {}
        self._sliced_states = {}
        self._cooked_states = {}
        self._broken_states = {}
        self._dirty_states = {}
        self._filled_states = {}
        self._parent_receptacle = {}
        self._geom_to_object_id = {}
        self._object_colors = {}

        for idx, (obj_id, spec) in enumerate(self._scene_spec.objects.items(), start=1):
            if spec.openable:
                self._openness_states[obj_id] = 0.0
            if spec.toggleable:
                self._toggled_states[obj_id] = spec.initial_toggled
                self._apply_toggle_light(spec, spec.initial_toggled)
            for gname in spec.geom_names:
                gid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if gid >= 0:
                    self._geom_to_object_id[gid] = obj_id
            r = (idx * 73) % 200 + 40
            g = (idx * 151) % 200 + 40
            b = (idx * 211) % 200 + 40
            self._object_colors[obj_id] = (r, g, b)

        self._sync_camera_to_data()
        mujoco.mj_forward(self._model, self._data)
        self._step_physics(10)
        self._recompute_initial_receptacles()

    def _recompute_initial_receptacles(self) -> None:
        """Infer initial parentReceptacles for pickupable objects based on XY/Z proximity."""
        receptacles = [s for s in self._scene_spec.objects.values() if s.receptacle]
        for oid, spec in self._scene_spec.objects.items():
            if not spec.pickupable:
                continue
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
            if bid < 0:
                continue
            pos = self._data.xpos[bid]
            for rec in receptacles:
                if rec.object_id == oid:
                    continue
                rbid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, rec.body_name)
                if rbid < 0:
                    continue
                rpos = self._data.xpos[rbid]
                tmpl = ASSET_CATALOG.get(rec.object_type)
                hx, hy, _ = tmpl.half_size if tmpl is not None else (0.5, 0.5, 0.4)
                if abs(pos[0] - rpos[0]) <= hx + 0.05 and abs(pos[1] - rpos[1]) <= hy + 0.05 and pos[2] >= rpos[2] - 0.05:
                    self._parent_receptacle[oid] = rec.object_id
                    break

    def _init_agents(self, count: int, sx: float, sy: float) -> None:
        self.agentCount = max(1, int(count))
        self._agents = []
        for idx in range(self.agentCount):
            offset_x = (idx - (self.agentCount - 1) / 2.0) * 0.45 if self.agentCount > 1 else 0.0
            self._agents.append(
                _AgentState(
                    xy=np.array([sx + offset_x, sy], dtype=np.float64),
                    yaw=normalize_angle_deg(self._scene_spec.agent_start_yaw),
                    horizon=float(self._scene_spec.agent_start_horizon),
                    is_standing=True,
                    held_object_id=None,
                )
            )
        self._active_agent_id = 0

    @property
    def _agent_xy(self) -> np.ndarray:
        return self._agents[self._active_agent_id].xy

    @_agent_xy.setter
    def _agent_xy(self, value: np.ndarray) -> None:
        self._agents[self._active_agent_id].xy = value

    @property
    def _agent_yaw(self) -> float:
        return self._agents[self._active_agent_id].yaw

    @_agent_yaw.setter
    def _agent_yaw(self, value: float) -> None:
        self._agents[self._active_agent_id].yaw = value

    @property
    def _agent_horizon(self) -> float:
        return self._agents[self._active_agent_id].horizon

    @_agent_horizon.setter
    def _agent_horizon(self, value: float) -> None:
        self._agents[self._active_agent_id].horizon = value

    @property
    def _is_standing(self) -> bool:
        return self._agents[self._active_agent_id].is_standing

    @_is_standing.setter
    def _is_standing(self, value: bool) -> None:
        self._agents[self._active_agent_id].is_standing = value

    @property
    def _held_object_id(self) -> Optional[str]:
        return self._agents[self._active_agent_id].held_object_id

    @_held_object_id.setter
    def _held_object_id(self, value: Optional[str]) -> None:
        self._agents[self._active_agent_id].held_object_id = value

    def _eye_height(self, agent_id: Optional[int] = None) -> float:
        ag = self._agents[self._active_agent_id if agent_id is None else agent_id]
        return self.STANDING_EYE_HEIGHT if ag.is_standing else self.CROUCHING_EYE_HEIGHT

    def _agent_camera_pos_mj(self, agent_id: Optional[int] = None) -> np.ndarray:
        ag = self._agents[self._active_agent_id if agent_id is None else agent_id]
        return np.array([ag.xy[0], ag.xy[1], self._eye_height(agent_id)], dtype=np.float64)

    def _is_robot_mode(self) -> bool:
        return self.agentMode in ("arm", "locobot", "stretch", "robot")

    def _sync_camera_to_data(self) -> None:
        if self._mocap_cam_id >= 0:
            pos = self._agent_camera_pos_mj()
            mat = camera_mat_mujoco(self._agent_yaw, self._agent_horizon)
            quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, mat.flatten())
            self._data.mocap_pos[self._mocap_cam_id] = pos
            self._data.mocap_quat[self._mocap_cam_id] = quat

        for idx, mocap_id in enumerate(self._robot_mocap_ids):
            if mocap_id < 0:
                continue
            if self._is_robot_mode() and idx < len(self._agents):
                ag = self._agents[idx]
                self._data.mocap_pos[mocap_id] = np.array([ag.xy[0], ag.xy[1], 0.0], dtype=np.float64)
                yaw_rad = math.radians(ag.yaw)
                self._data.mocap_quat[mocap_id] = np.array(
                    [math.cos(-yaw_rad / 2.0), 0.0, 0.0, math.sin(-yaw_rad / 2.0)], dtype=np.float64
                )
            else:
                self._data.mocap_pos[mocap_id] = np.array([0.0, 0.0, -10.0], dtype=np.float64)

    def _sync_held_object(self) -> None:
        for idx, ag in enumerate(self._agents):
            if ag.held_object_id is None:
                continue
            spec = self._scene_spec.objects.get(ag.held_object_id)
            if spec is None:
                continue
            qpos_adr, dof_adr = self._get_freejoint_addrs(spec.body_name)
            if qpos_adr < 0:
                continue
            ee_id = self._ee_site_ids[idx] if idx < len(self._ee_site_ids) else -1
            if self._is_robot_mode() and ee_id >= 0:
                target_pos = self._data.site_xpos[ee_id].copy()
            else:
                cam_pos = self._agent_camera_pos_mj(idx)
                forward, right, up = camera_vectors_mujoco(ag.yaw, ag.horizon)
                target_pos = cam_pos + 0.45 * forward - 0.16 * up + 0.14 * right
            self._data.qpos[qpos_adr : qpos_adr + 3] = target_pos
            self._data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
            self._data.qvel[dof_adr : dof_adr + 6] = 0.0

    def start_recording(self, physics_stride: int = 5) -> None:
        """Start recording smooth video frames during physics steps."""
        self._recording = True
        self._record_stride = max(1, int(physics_stride))
        self._recorded_fpv = []
        self._recorded_3pv = []
        self._capture_recording_frame()

    def stop_recording(
        self,
        path: Optional[str] = None,
        fps: int = 20,
        view: str = "auto",
    ) -> List[np.ndarray]:
        """Stop recording and optionally save video (.mp4, .gif, .webp).

        view: "fpv", "3pv", "both" (side-by-side), or "auto" ("both" if 3PV active else "fpv").
        """
        self._recording = False
        if view == "auto":
            view = "both" if self._recorded_3pv else "fpv"
        if view == "both" and self._recorded_3pv:
            frames = combine_side_by_side(self._recorded_fpv, self._recorded_3pv)
        elif view == "3pv" and self._recorded_3pv:
            frames = list(self._recorded_3pv)
        else:
            frames = list(self._recorded_fpv)

        if path is not None and frames:
            save_video(frames, path, fps=fps)
        return frames

    def _capture_recording_frame(self) -> None:
        if not self._recording or self._renderer is None:
            return
        self._sync_camera_to_data()
        mujoco.mj_forward(self._model, self._data)
        self._renderer.disable_depth_rendering()
        self._renderer.disable_segmentation_rendering()
        self._renderer.update_scene(self._data, camera="agent_camera")
        self._recorded_fpv.append(self._renderer.render().copy())
        if self._third_party_active:
            self._renderer.update_scene(self._data, camera="third_party_camera")
            self._recorded_3pv.append(self._renderer.render().copy())

    def _step_physics(self, n_steps: int) -> None:
        for i in range(max(1, n_steps)):
            self._sync_camera_to_data()
            self._sync_held_object()
            mujoco.mj_step(self._model, self._data)
            if self._recording and (i + 1) % self._record_stride == 0:
                self._capture_recording_frame()
        self._sync_camera_to_data()
        self._sync_held_object()
        mujoco.mj_forward(self._model, self._data)

    def _get_freejoint_addrs(self, body_name: str) -> Tuple[int, int]:
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            return -1, -1
        jnt_num = int(self._model.body_jntnum[body_id])
        if jnt_num == 0:
            return -1, -1
        jnt_id = int(self._model.body_jntadr[body_id])
        if self._model.jnt_type[jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
            return -1, -1
        return int(self._model.jnt_qposadr[jnt_id]), int(self._model.jnt_dofadr[jnt_id])

    def _is_position_free(self, xy: np.ndarray) -> bool:
        xmin, xmax, ymin, ymax = self._scene_spec.room_bounds
        margin = self.AGENT_RADIUS + 0.05
        if xy[0] < xmin + margin or xy[0] > xmax - margin:
            return False
        if xy[1] < ymin + margin or xy[1] > ymax - margin:
            return False

        held_body_id = -1
        if self._held_object_id is not None and self._held_object_id in self._scene_spec.objects:
            held_body_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, self._scene_spec.objects[self._held_object_id].body_name
            )

        geomid_out = np.zeros(1, dtype=np.int32)
        geomgroup = np.array([1, 0, 1, 1, 1, 1], dtype=np.uint8)
        for z_check in (0.25, 0.55, 0.85):
            pnt = np.array([xy[0], xy[1], z_check], dtype=np.float64)
            for k in range(8):
                ang = k * (math.pi / 4.0)
                vec = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                dist = mujoco.mj_ray(
                    self._model,
                    self._data,
                    pnt,
                    vec,
                    geomgroup,
                    1,
                    held_body_id,
                    geomid_out,
                )
                if 0.0 <= dist < self.AGENT_RADIUS:
                    return False
        return True

    def _apply_toggle_light(self, spec: ObjectSpec, state: bool) -> None:
        if spec.light_name:
            lid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_LIGHT, spec.light_name)
            if lid >= 0:
                self._model.light_active[lid] = 1 if state else 0
                if state:
                    self._model.light_diffuse[lid] = np.array([0.95, 0.90, 0.70], dtype=np.float32)
                else:
                    self._model.light_diffuse[lid] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        # Toggle visual FX geoms (multi-jet gas burner flames, microwave glow, faucet water stream)
        for gn in spec.geom_names:
            if gn.endswith("_toggle_fx") or "_toggle_fx_" in gn:
                gid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gn)
                if gid >= 0:
                    self._model.geom_rgba[gid, 3] = 0.92 if state else 0.0
        # Rotate StoveKnob joint when toggled ON/OFF
        if spec.object_type == "StoveKnob" and spec.joint_name:
            jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, spec.joint_name)
            if jnt_id >= 0:
                qpos_adr = int(self._model.jnt_qposadr[jnt_id])
                self._data.qpos[qpos_adr] = 1.25 if state else 0.0
                mujoco.mj_forward(self._model, self._data)

    def reset(self, scene: Optional[str] = None) -> Event:
        """Reset the simulator to the current or a new scene."""
        if self._stopped:
            self._stopped = False
        target_scene = scene if scene is not None else self.scene_name
        self._load_scene(target_scene)
        self.last_event = self._render_and_build_event(
            last_action="Reset",
            success=True,
            error_message="",
        )
        return self.last_event

    def stop(self) -> None:
        """Release MuJoCo renderer resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._stopped = True

    def step(
        self,
        action: Union[str, Dict[str, Any]],
        **kwargs: Any,
    ) -> Event:
        """Execute an AI2-THOR action and return the resulting Event."""
        if self._stopped:
            raise RuntimeError("Controller has been stopped. Call reset() to restart.")

        if isinstance(action, dict):
            params = dict(action)
            action_name = str(params.pop("action"))
            params.update(kwargs)
        else:
            action_name = str(action)
            params = dict(kwargs)

        agent_id = int(params.pop("agentId", 0))
        if agent_id < 0 or agent_id >= len(self._agents):
            raise ValueError(f"Invalid agentId={agent_id} for agentCount={self.agentCount}")
        self._active_agent_id = agent_id

        success = True
        error_message = ""
        action_return: Any = None

        if action_name in ("MoveAhead", "MoveBack", "MoveLeft", "MoveRight"):
            success, error_message = self._act_move(action_name, params)
        elif action_name in ("RotateLeft", "RotateRight"):
            success, error_message = self._act_rotate(action_name, params)
        elif action_name in ("LookUp", "LookDown"):
            success, error_message = self._act_look(action_name, params)
        elif action_name == "Crouch":
            self._is_standing = False
        elif action_name == "Stand":
            self._is_standing = True
        elif action_name in ("Teleport", "TeleportFull"):
            success, error_message = self._act_teleport(params)
        elif action_name == "PickupObject":
            success, error_message = self._act_pickup(params)
        elif action_name == "PutObject":
            success, error_message = self._act_put(params)
        elif action_name == "DropHandObject":
            success, error_message = self._act_drop()
        elif action_name == "ThrowObject":
            success, error_message = self._act_throw(params)
        elif action_name in ("OpenObject", "CloseObject"):
            success, error_message = self._act_open_close(action_name, params)
        elif action_name in ("ToggleObjectOn", "ToggleObjectOff"):
            success, error_message = self._act_toggle(action_name, params)
        elif action_name == "SliceObject":
            success, error_message = self._act_slice(params)
        elif action_name == "BreakObject":
            success, error_message = self._act_break(params)
        elif action_name == "CookObject":
            success, error_message = self._act_cook(params)
        elif action_name in ("DirtyObject", "CleanObject"):
            success, error_message = self._act_dirty_clean(action_name, params)
        elif action_name in ("FillObjectWithLiquid", "EmptyLiquidFromObject"):
            success, error_message = self._act_liquid(action_name, params)
        elif action_name in ("PushObject", "PullObject"):
            success, error_message = self._act_push_pull(action_name, params)
        elif action_name == "SetRobotJoints":
            success, error_message = self._act_set_robot_joints(params)
        elif action_name == "MoveArm":
            success, error_message = self._act_move_arm(params)
        elif action_name == "AddThirdPartyCamera":
            success, error_message = self._act_add_third_party_camera(params)
        elif action_name == "GetReachablePositions":
            action_return = self._act_get_reachable_positions(params)
        elif action_name == "Initialize":
            self._act_initialize(params)
        elif action_name in ("Pass", "Done"):
            pass
        else:
            success = False
            error_message = f"Unknown action: {action_name}"

        self._step_physics(self.physicsStepCount)
        self.last_event = self._render_and_build_event(
            last_action=action_name,
            success=success,
            error_message=error_message,
            action_return=action_return,
        )
        return self.last_event

    def _act_initialize(self, params: Dict[str, Any]) -> None:
        if "agentCount" in params:
            new_count = max(1, int(params["agentCount"]))
            if new_count != self.agentCount:
                self.agentCount = new_count
                self._load_scene(self.scene_name)
        if "gridSize" in params:
            self.gridSize = float(params["gridSize"])
        if "rotateStepDegrees" in params:
            self.rotateStepDegrees = float(params["rotateStepDegrees"])
        if "visibilityDistance" in params:
            self.visibilityDistance = float(params["visibilityDistance"])
        if "fieldOfView" in params:
            self.fieldOfView = float(params["fieldOfView"])
            cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "agent_camera")
            if cam_id >= 0:
                self._model.cam_fovy[cam_id] = self.fieldOfView
        if "renderImage" in params:
            self.renderImage = bool(params["renderImage"])
        if "renderDepthImage" in params:
            self.renderDepthImage = bool(params["renderDepthImage"])
        if "renderInstanceSegmentation" in params:
            self.renderInstanceSegmentation = bool(params["renderInstanceSegmentation"])
        if (self.renderImage or self.renderDepthImage or self.renderInstanceSegmentation) and self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, height=self.height, width=self.width)

    def _act_move(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        magnitude = float(params.get("moveMagnitude", self.gridSize))
        forward, right, _ = camera_vectors_mujoco(self._agent_yaw, 0.0)
        if action_name == "MoveAhead":
            delta = forward[:2] * magnitude
        elif action_name == "MoveBack":
            delta = -forward[:2] * magnitude
        elif action_name == "MoveRight":
            delta = right[:2] * magnitude
        else:
            delta = -right[:2] * magnitude

        steps = max(1, int(math.ceil(magnitude / 0.1)))
        for s in range(1, steps + 1):
            candidate = self._agent_xy + delta * (s / steps)
            if not self._is_position_free(candidate):
                return False, f"{action_name} blocked by obstacle or wall."

        self._agent_xy = self._agent_xy + delta
        return True, ""

    def _act_rotate(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        degrees = float(params.get("degrees", self.rotateStepDegrees))
        if action_name == "RotateRight":
            self._agent_yaw = normalize_angle_deg(self._agent_yaw + degrees)
        else:
            self._agent_yaw = normalize_angle_deg(self._agent_yaw - degrees)
        return True, ""

    def _act_look(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        degrees = float(params.get("degrees", 30.0))
        if action_name == "LookDown":
            new_h = self._agent_horizon + degrees
        else:
            new_h = self._agent_horizon - degrees
        self._agent_horizon = float(np.clip(new_h, -60.0, 60.0))
        return True, ""

    def _act_teleport(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        force = bool(params.get("forceAction", False))
        if "position" in params and params["position"] is not None:
            pos_mj = ai2thor_to_mujoco_pos(params["position"])
            candidate = pos_mj[:2]
            if not force and not self._is_position_free(candidate):
                return False, "Teleport target position is blocked."
            self._agent_xy = candidate
        if "rotation" in params and params["rotation"] is not None:
            rot = params["rotation"]
            if "y" in rot:
                self._agent_yaw = normalize_angle_deg(float(rot["y"]))
        if "horizon" in params and params["horizon"] is not None:
            self._agent_horizon = float(np.clip(float(params["horizon"]), -60.0, 60.0))
        if "standing" in params and params["standing"] is not None:
            self._is_standing = bool(params["standing"])
        return True, ""

    def _object_distance(self, spec: ObjectSpec) -> float:
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
        if body_id < 0:
            return float("inf")
        obj_pos = self._data.xpos[body_id]
        cam_pos = self._agent_camera_pos_mj()
        return float(np.linalg.norm(obj_pos - cam_pos))

    def _resolve_target(self, params: Dict[str, Any], max_dist_scale: float = 1.0) -> Tuple[Optional[ObjectSpec], str]:
        obj_id = params.get("objectId")
        if not obj_id or obj_id not in self._scene_spec.objects:
            return None, f"Invalid objectId: {obj_id}"
        spec = self._scene_spec.objects[obj_id]
        dist = self._object_distance(spec)
        if dist > self.visibilityDistance * max_dist_scale and not params.get("forceAction", False):
            return None, f"Object {obj_id} is too far ({dist:.2f}m)."
        return spec, ""

    def _act_pickup(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        if self._held_object_id is not None:
            return False, f"Agent is already holding {self._held_object_id}."
        spec, err = self._resolve_target(params)
        if spec is None:
            return False, err
        if not spec.pickupable:
            return False, f"Object {spec.object_id} is not pickupable."
        force = bool(params.get("forceAction", False))
        parent_id = self._parent_receptacle.get(spec.object_id)
        if not force and parent_id and parent_id in self._scene_spec.objects:
            parent_spec = self._scene_spec.objects[parent_id]
            if parent_spec.openable and self._openness_states.get(parent_id, 0.0) <= 0.05:
                return False, f"Cannot pick up {spec.object_id}: receptacle {parent_id} is closed."
        self._held_object_id = spec.object_id
        self._parent_receptacle[spec.object_id] = None
        self._sync_held_object()
        return True, ""

    def _act_put(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        if self._held_object_id is None:
            return False, "Agent is not holding any object."
        target_spec, err = self._resolve_target(params, max_dist_scale=1.5)
        if target_spec is None:
            return False, err
        if not target_spec.receptacle:
            return False, f"Object {target_spec.object_id} is not a receptacle."
        force = bool(params.get("forceAction", False))
        if not force and target_spec.openable and self._openness_states.get(target_spec.object_id, 0.0) <= 0.05:
            return False, f"Cannot put object into closed receptacle {target_spec.object_id}."

        held_spec = self._scene_spec.objects[self._held_object_id]
        qpos_adr, dof_adr = self._get_freejoint_addrs(held_spec.body_name)
        target_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, target_spec.body_name)
        if qpos_adr >= 0 and target_body_id >= 0:
            tpos = self._data.xpos[target_body_id].copy()
            place_z = target_spec.surface_z + 0.08 if target_spec.surface_z is not None else tpos[2] + 0.10
            self._data.qpos[qpos_adr : qpos_adr + 3] = np.array([tpos[0], tpos[1], place_z])
            self._data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
            self._data.qvel[dof_adr : dof_adr + 6] = 0.0

        placed_id = self._held_object_id
        self._held_object_id = None
        self._parent_receptacle[placed_id] = target_spec.object_id
        self._step_physics(40)
        return True, ""

    def _act_drop(self) -> Tuple[bool, str]:
        if self._held_object_id is None:
            return False, "Agent is not holding any object."
        self._parent_receptacle[self._held_object_id] = None
        self._held_object_id = None
        self._step_physics(60)
        return True, ""

    def _act_throw(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        if self._held_object_id is None:
            return False, "Agent is not holding any object."
        magnitude = float(params.get("moveMagnitude", 150.0))
        speed = max(1.0, magnitude / 40.0)
        held_spec = self._scene_spec.objects[self._held_object_id]
        _, dof_adr = self._get_freejoint_addrs(held_spec.body_name)
        if dof_adr >= 0:
            forward, _, up = camera_vectors_mujoco(self._agent_yaw, self._agent_horizon)
            self._data.qvel[dof_adr : dof_adr + 3] = forward * speed + up * 1.2
            self._data.qvel[dof_adr + 3 : dof_adr + 6] = 0.0
        self._parent_receptacle[self._held_object_id] = None
        self._held_object_id = None
        self._step_physics(60)
        return True, ""

    def _act_open_close(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params, max_dist_scale=1.5)
        if spec is None:
            return False, err
        if not spec.openable:
            return False, f"Object {spec.object_id} is not openable."
        openness = float(params.get("openness", 1.0)) if action_name == "OpenObject" else 0.0
        openness = float(np.clip(openness, 0.0, 1.0))
        if spec.joint_name:
            jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, spec.joint_name)
            if jnt_id >= 0:
                qpos_adr = int(self._model.jnt_qposadr[jnt_id])
                closed_val, open_val = spec.open_range
                self._data.qpos[qpos_adr] = closed_val + openness * (open_val - closed_val)
                mujoco.mj_forward(self._model, self._data)
        # Reveal articulated door/drawer/interior geoms while open (hidden at 0 to avoid z-fighting with FBX)
        for gn in spec.geom_names:
            if gn.endswith(("_door_geom", "_door_handle")) or "_open_fx" in gn:
                gid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gn)
                if gid >= 0:
                    if "_open_fx" in gn:
                        self._model.geom_rgba[gid, 3] = 0.90 if openness > 0.05 else 0.0
                    else:
                        self._model.geom_rgba[gid, 3] = 1.0 if openness > 0.02 else 0.0
        # Make outer closed Fridge shell translucent while open so interior shelves & Egg are clearly visible
        if spec.object_type == "Fridge" and spec.geom_names:
            main_gid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, spec.geom_names[0])
            if main_gid >= 0:
                self._model.geom_rgba[main_gid, 3] = 0.20 if openness > 0.05 else 1.0
        self._openness_states[spec.object_id] = openness
        # Make static architectural CabinetMat translucent while any Cabinet is open so items inside (WineBottle/Cup/Plate) are visible
        if spec.object_type == "Cabinet":
            any_cab_open = any(
                self._openness_states.get(oid, 0.0) > 0.05
                for oid, s in self._scene_spec.objects.items()
                if s.object_type == "Cabinet"
            )
            mid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_CabinetMat")
            if mid >= 0:
                self._model.mat_rgba[mid, 3] = 0.25 if any_cab_open else 1.0
        return True, ""

    def _act_toggle(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params, max_dist_scale=1.5)
        if spec is None:
            return False, err
        if not spec.toggleable:
            return False, f"Object {spec.object_id} is not toggleable."
        new_state = action_name == "ToggleObjectOn"
        self._toggled_states[spec.object_id] = new_state
        self._apply_toggle_light(spec, new_state)
        return True, ""

    def _has_active_nearby(self, object_types: Tuple[str, ...], ref_pos_mj: np.ndarray, max_dist: float) -> bool:
        for oid, s in self._scene_spec.objects.items():
            if s.object_type in object_types and self._toggled_states.get(oid, False):
                bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, s.body_name)
                if bid >= 0 and float(np.linalg.norm(self._data.xpos[bid] - ref_pos_mj)) <= max_dist:
                    return True
        return False

    def _spawn_sliced_pieces(self, spec: ObjectSpec) -> None:
        """Replace a sliced object with 2 physical sliced sub-objects in MuJoCo."""
        derived_type = "EggCracked" if spec.object_type == "Egg" else f"{spec.object_type}Sliced"
        tmpl = ASSET_CATALOG.get(derived_type)
        if tmpl is None:
            return

        bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
        orig_pos = self._data.xpos[bid].copy() if bid >= 0 else np.zeros(3)
        parent_rec = self._parent_receptacle.get(spec.object_id)

        # Save existing joint states & mocap poses before recompiling XML
        saved_qpos: Dict[str, np.ndarray] = {}
        saved_qvel: Dict[str, np.ndarray] = {}
        for jid in range(self._model.njnt):
            jname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if not jname:
                continue
            qadr = int(self._model.jnt_qposadr[jid])
            dadr = int(self._model.jnt_dofadr[jid])
            jtype = int(self._model.jnt_type[jid])
            nq = 7 if jtype == mujoco.mjtJoint.mjJNT_FREE else (4 if jtype == mujoco.mjtJoint.mjJNT_BALL else 1)
            nv = 6 if jtype == mujoco.mjtJoint.mjJNT_FREE else (3 if jtype == mujoco.mjtJoint.mjJNT_BALL else 1)
            saved_qpos[jname] = self._data.qpos[qadr : qadr + nq].copy()
            saved_qvel[jname] = self._data.qvel[dadr : dadr + nv].copy()
        saved_ctrl = self._data.ctrl.copy() if self._model.nu > 0 else None
        saved_mocap_pos = self._data.mocap_pos.copy() if self._model.nmocap > 0 else None
        saved_mocap_quat = self._data.mocap_quat.copy() if self._model.nmocap > 0 else None

        root = ET.fromstring(self._scene_spec.xml)
        worldbody = root.find("worldbody")
        if worldbody is None:
            return

        # Hide original body below floor and disable its collisions
        for b in worldbody.findall("body"):
            if b.get("name") == spec.body_name:
                b.set("pos", "0 0 -10")
                for g in b.findall("geom"):
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
                break

        # Spawn 2 sliced pieces
        new_specs: List[ObjectSpec] = []
        for piece_idx, dx in enumerate((-0.045, 0.045), start=1):
            p_pos = (float(orig_pos[0] + dx), float(orig_pos[1]), float(orig_pos[2] + 0.01))
            bname = f"{spec.body_name}_sliced_{piece_idx}"
            _, gnames = build_asset_geoms(worldbody, tmpl, body_name=bname, pos=p_pos, freejoint=True)
            oid = f"{spec.object_id}|{derived_type}_{piece_idx}"
            new_spec = ObjectSpec(
                object_id=oid,
                object_type=derived_type,
                name=f"{derived_type}_{piece_idx}",
                body_name=bname,
                geom_names=gnames,
                pickupable=tmpl.pickupable,
                cookable=tmpl.cookable,
                salient_materials=tmpl.salient_materials,
                mass=tmpl.mass,
            )
            self._scene_spec.objects[oid] = new_spec
            self._parent_receptacle[oid] = parent_rec
            new_specs.append(new_spec)

        # Hide original from future pickup
        spec.pickupable = False
        self._parent_receptacle[spec.object_id] = None

        self._scene_spec.xml = ET.tostring(root, encoding="unicode")
        self._model = mujoco.MjModel.from_xml_string(self._scene_spec.xml)
        self._data = mujoco.MjData(self._model)

        cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "agent_camera")
        if cam_id >= 0:
            self._model.cam_fovy[cam_id] = self.fieldOfView

        # Restore joint states
        for jid in range(self._model.njnt):
            jname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if jname and jname in saved_qpos:
                qadr = int(self._model.jnt_qposadr[jid])
                dadr = int(self._model.jnt_dofadr[jid])
                self._data.qpos[qadr : qadr + len(saved_qpos[jname])] = saved_qpos[jname]
                self._data.qvel[dadr : dadr + len(saved_qvel[jname])] = saved_qvel[jname]
        # Keep original body parked underground
        orig_fj_qadr, orig_fj_dadr = self._get_freejoint_addrs(spec.body_name)
        if orig_fj_qadr >= 0:
            self._data.qpos[orig_fj_qadr : orig_fj_qadr + 3] = np.array([0.0, 0.0, -10.0])
            self._data.qvel[orig_fj_dadr : orig_fj_dadr + 6] = 0.0

        if saved_ctrl is not None and self._model.nu == len(saved_ctrl):
            self._data.ctrl[:] = saved_ctrl
        if saved_mocap_pos is not None and self._model.nmocap == len(saved_mocap_pos):
            self._data.mocap_pos[:] = saved_mocap_pos
            self._data.mocap_quat[:] = saved_mocap_quat

        # Re-apply toggled light states & rebuild geom->object_id map
        for oid, s in self._scene_spec.objects.items():
            if s.toggleable:
                self._apply_toggle_light(s, self._toggled_states.get(oid, False))
        self._geom_to_object_id = {}
        for idx_o, (oid, s) in enumerate(self._scene_spec.objects.items(), start=1):
            for gname in s.geom_names:
                gid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if gid >= 0:
                    self._geom_to_object_id[gid] = oid
            if oid not in self._object_colors:
                self._object_colors[oid] = ((idx_o * 73) % 200 + 40, (idx_o * 151) % 200 + 40, (idx_o * 211) % 200 + 40)

        if self._renderer is not None:
            self._renderer.close()
            self._renderer = mujoco.Renderer(self._model, height=self.height, width=self.width)
        mujoco.mj_forward(self._model, self._data)

    def _act_slice(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params)
        if spec is None:
            return False, err
        if not spec.sliceable:
            return False, f"Object {spec.object_id} is not sliceable."
        if self._sliced_states.get(spec.object_id, False):
            return False, f"Object {spec.object_id} is already sliced."
        force = bool(params.get("forceAction", False))
        if not force:
            if self._held_object_id is None:
                return False, "Agent must be holding a Knife or ButterKnife to slice."
            held_type = self._scene_spec.objects[self._held_object_id].object_type
            if held_type not in ("Knife", "ButterKnife"):
                return False, f"Cannot slice with {held_type}; hold a Knife or ButterKnife."
        self._sliced_states[spec.object_id] = True
        self._spawn_sliced_pieces(spec)
        return True, ""

    def _act_break(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params)
        if spec is None:
            return False, err
        if not spec.breakable:
            return False, f"Object {spec.object_id} is not breakable."
        self._broken_states[spec.object_id] = True
        return True, ""

    def _act_cook(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params)
        if spec is None:
            return False, err
        if not spec.cookable:
            return False, f"Object {spec.object_id} is not cookable."
        force = bool(params.get("forceAction", False))
        if not force:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
            pos_mj = self._data.xpos[bid] if bid >= 0 else self._agent_camera_pos_mj()
            if not self._has_active_nearby(("StoveBurner", "Microwave", "Toaster"), pos_mj, max_dist=1.0):
                return False, f"No active heat source (StoveBurner/Microwave/Toaster) near {spec.object_id}."
        self._cooked_states[spec.object_id] = True
        return True, ""

    def _act_dirty_clean(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params)
        if spec is None:
            return False, err
        if not spec.dirtyable:
            return False, f"Object {spec.object_id} is not dirtyable."
        force = bool(params.get("forceAction", False))
        if action_name == "CleanObject" and not force:
            held_ok = (
                self._held_object_id is not None
                and self._scene_spec.objects[self._held_object_id].object_type in ("DishSponge", "Cloth")
            )
            cam_pos = self._agent_camera_pos_mj()
            faucet_ok = self._has_active_nearby(("Faucet", "Sink"), cam_pos, max_dist=self.visibilityDistance * 1.5)
            if not (held_ok or faucet_ok):
                return False, "CleanObject requires an active Faucet/Sink nearby or holding a DishSponge/Cloth."
        self._dirty_states[spec.object_id] = action_name == "DirtyObject"
        return True, ""

    def _act_liquid(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params)
        if spec is None:
            return False, err
        if not spec.can_fill_with_liquid:
            return False, f"Object {spec.object_id} cannot be filled with liquid."
        force = bool(params.get("forceAction", False))
        if action_name == "FillObjectWithLiquid" and not force:
            cam_pos = self._agent_camera_pos_mj()
            if not self._has_active_nearby(("Faucet", "Sink"), cam_pos, max_dist=self.visibilityDistance * 1.5):
                return False, "FillObjectWithLiquid requires an active Faucet/Sink nearby."
        if action_name == "FillObjectWithLiquid":
            self._filled_states[spec.object_id] = str(params.get("fillLiquid", "water"))
        else:
            self._filled_states[spec.object_id] = None
        return True, ""

    def _act_push_pull(self, action_name: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        spec, err = self._resolve_target(params)
        if spec is None:
            return False, err
        _, dof_adr = self._get_freejoint_addrs(spec.body_name)
        if dof_adr < 0:
            return False, f"Object {spec.object_id} is static and cannot be pushed/pulled."
        magnitude = float(params.get("moveMagnitude", 100.0))
        speed = max(0.3, magnitude / 100.0)
        forward, _, _ = camera_vectors_mujoco(self._agent_yaw, 0.0)
        direction = forward if action_name == "PushObject" else -forward
        self._data.qvel[dof_adr : dof_adr + 3] = direction * speed
        self._step_physics(30)
        return True, ""

    def _act_set_robot_joints(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        base = self._active_agent_id * 5
        if self._model.nu < base + 5:
            return False, "Scene does not have robot actuators for this agent."
        if "lift" in params:
            self._data.ctrl[base + 0] = float(np.clip(float(params["lift"]), -0.25, 0.35))
        if "shoulder" in params:
            self._data.ctrl[base + 1] = float(np.clip(float(params["shoulder"]), -1.57, 1.57))
        if "elbow" in params:
            self._data.ctrl[base + 2] = float(np.clip(float(params["elbow"]), -1.57, 1.57))
        if "gripper" in params:
            g = float(np.clip(float(params["gripper"]), -0.03, 0.03))
            self._data.ctrl[base + 3] = -g
            self._data.ctrl[base + 4] = g
        self._step_physics(40)
        return True, ""

    def _act_move_arm(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        base = self._active_agent_id * 5
        if self._model.nu < base + 5:
            return False, "Scene does not have robot actuators for this agent."
        pos = params.get("position", {})
        # AI2-THOR MoveArm position is relative to agent/arm base (x: right, y: up, z: forward)
        rx = float(pos.get("x", 0.0))
        ry = float(pos.get("y", 0.7))
        rz = float(pos.get("z", 0.45))

        # Lift height relative to 0.55m base
        lift = float(np.clip(ry - 0.55, -0.25, 0.35))
        # 2-link planar IK in XY (link1=0.28, link2=0.27)
        l1, l2 = 0.28, 0.27
        dist = math.hypot(rx, rz)
        dist = float(np.clip(dist, 0.08, l1 + l2 - 0.01))
        cos_e = (dist * dist - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        cos_e = float(np.clip(cos_e, -1.0, 1.0))
        elbow = -math.acos(cos_e)
        target_ang = math.atan2(-rx, rz)
        shoulder = target_ang - math.atan2(l2 * math.sin(elbow), l1 + l2 * math.cos(elbow))

        self._data.ctrl[base + 0] = lift
        self._data.ctrl[base + 1] = float(np.clip(shoulder, -1.57, 1.57))
        self._data.ctrl[base + 2] = float(np.clip(elbow, -1.57, 1.57))
        self._step_physics(50)
        return True, ""

    def _act_add_third_party_camera(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        if self._tp_cam_mocap_id < 0:
            return False, "Scene does not have a third_party_camera."
        pos = params.get("position", {"x": 1.8, "y": 1.6, "z": -1.8})
        rot = params.get("rotation", {"x": 20.0, "y": 315.0, "z": 0.0})
        fov = float(params.get("fieldOfView", 65.0))

        pos_mj = ai2thor_to_mujoco_pos(pos)
        yaw_deg = float(rot.get("y", 0.0))
        horizon_deg = float(rot.get("x", 0.0))
        mat = camera_mat_mujoco(yaw_deg, horizon_deg)
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, mat.flatten())

        self._data.mocap_pos[self._tp_cam_mocap_id] = pos_mj
        self._data.mocap_quat[self._tp_cam_mocap_id] = quat
        tp_cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, "third_party_camera")
        if tp_cam_id >= 0:
            self._model.cam_fovy[tp_cam_id] = fov
        self._third_party_active = True
        return True, ""

    def _act_get_reachable_positions(self, params: Dict[str, Any]) -> List[Dict[str, float]]:
        step = float(params.get("gridSize", self.gridSize))
        xmin, xmax, ymin, ymax = self._scene_spec.room_bounds
        positions: List[Dict[str, float]] = []
        x = xmin + step
        while x < xmax - step + 1e-6:
            y = ymin + step
            while y < ymax - step + 1e-6:
                if self._is_position_free(np.array([x, y], dtype=np.float64)):
                    positions.append(mujoco_to_ai2thor_pos(np.array([x, y, self._eye_height()])))
                y += step
            x += step
        return positions

    def _is_object_visible_ray(self, spec: ObjectSpec) -> bool:
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
        if body_id < 0:
            return False
        obj_pos = self._data.xpos[body_id]
        cam_pos = self._agent_camera_pos_mj()
        diff = obj_pos - cam_pos
        dist = float(np.linalg.norm(diff))
        if dist > self.visibilityDistance or dist < 1e-4:
            return False
        forward, _, _ = camera_vectors_mujoco(self._agent_yaw, self._agent_horizon)
        cos_ang = float(np.dot(diff / dist, forward))
        half_fov_rad = math.radians(self.fieldOfView * 0.65)
        return cos_ang >= math.cos(half_fov_rad)

    def _build_single_event(
        self,
        agent_id: int,
        last_action: str,
        success: bool,
        error_message: str,
        action_return: Any = None,
    ) -> Event:
        prev_active = self._active_agent_id
        self._active_agent_id = agent_id
        try:
            self._sync_camera_to_data()
            mujoco.mj_forward(self._model, self._data)

            rgb_frame: Optional[np.ndarray] = None
            depth_frame: Optional[np.ndarray] = None
            seg_frame: Optional[np.ndarray] = None
            instance_masks: Dict[str, np.ndarray] = {}
            instance_detections2d: Dict[str, np.ndarray] = {}
            third_party_frames: List[np.ndarray] = []
            visible_from_seg: Optional[set[str]] = None

            if self._renderer is not None:
                if self.renderImage:
                    self._renderer.disable_depth_rendering()
                    self._renderer.disable_segmentation_rendering()
                    self._renderer.update_scene(self._data, camera="agent_camera")
                    rgb_frame = self._renderer.render().copy()
                    if self._third_party_active:
                        self._renderer.update_scene(self._data, camera="third_party_camera")
                        third_party_frames.append(self._renderer.render().copy())

                if self.renderDepthImage:
                    self._renderer.enable_depth_rendering()
                    self._renderer.update_scene(self._data, camera="agent_camera")
                    depth_frame = self._renderer.render().copy()
                    self._renderer.disable_depth_rendering()

                if self.renderInstanceSegmentation:
                    self._renderer.enable_segmentation_rendering()
                    self._renderer.update_scene(self._data, camera="agent_camera")
                    raw_seg = self._renderer.render()
                    self._renderer.disable_segmentation_rendering()

                    seg_frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    geom_ids = raw_seg[:, :, 0]
                    obj_types = raw_seg[:, :, 1]
                    is_geom = obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)
                    visible_from_seg = set()

                    for gid, oid in self._geom_to_object_id.items():
                        mask = is_geom & (geom_ids == gid)
                        if np.any(mask):
                            if oid in instance_masks:
                                instance_masks[oid] = instance_masks[oid] | mask
                            else:
                                instance_masks[oid] = mask
                            seg_frame[mask] = self._object_colors[oid]

                    for oid, mask in instance_masks.items():
                        ys, xs = np.where(mask)
                        if len(xs) > 0:
                            instance_detections2d[oid] = np.array(
                                [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                                dtype=np.int32,
                            )
                            if self._object_distance(self._scene_spec.objects[oid]) <= self.visibilityDistance:
                                visible_from_seg.add(oid)

            objects_meta: List[Dict[str, Any]] = []
            for oid, spec in self._scene_spec.objects.items():
                body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
                pos_mj = self._data.xpos[body_id] if body_id >= 0 else np.zeros(3)
                quat_mj = self._data.xquat[body_id] if body_id >= 0 else np.array([1.0, 0.0, 0.0, 0.0])
                dist = self._object_distance(spec)
                if visible_from_seg is not None:
                    visible = oid in visible_from_seg
                else:
                    visible = self._is_object_visible_ray(spec)

                tmpl = ASSET_CATALOG.get(spec.object_type)
                hx, hy, hz = tmpl.half_size if tmpl is not None else (0.1, 0.1, 0.1)
                pos_thor = mujoco_to_ai2thor_pos(pos_mj)

                fill_liquid = self._filled_states.get(oid)
                objects_meta.append(
                    {
                        "objectId": oid,
                        "objectType": spec.object_type,
                        "name": spec.name,
                        "position": pos_thor,
                        "rotation": quat_to_ai2thor_euler(quat_mj),
                        "visible": visible,
                        "distance": dist,
                        "salientMaterials": list(spec.salient_materials),
                        "pickupable": spec.pickupable,
                        "isPickedUp": any(ag.held_object_id == oid for ag in self._agents),
                        "openable": spec.openable,
                        "isOpen": self._openness_states.get(oid, 0.0) > 0.05 if spec.openable else False,
                        "openness": self._openness_states.get(oid, 0.0),
                        "toggleable": spec.toggleable,
                        "isToggled": self._toggled_states.get(oid, False),
                        "receptacle": spec.receptacle,
                        "receptacleObjectIds": [
                            child_id for child_id, rec_id in self._parent_receptacle.items() if rec_id == oid
                        ]
                        if spec.receptacle
                        else [],
                        "parentReceptacles": [self._parent_receptacle[oid]] if self._parent_receptacle.get(oid) else [],
                        "sliceable": spec.sliceable,
                        "isSliced": self._sliced_states.get(oid, False),
                        "cookable": spec.cookable,
                        "isCooked": self._cooked_states.get(oid, False),
                        "breakable": spec.breakable,
                        "isBroken": self._broken_states.get(oid, False),
                        "dirtyable": spec.dirtyable,
                        "isDirty": self._dirty_states.get(oid, False),
                        "canFillWithLiquid": spec.can_fill_with_liquid,
                        "isFilledWithLiquid": fill_liquid is not None,
                        "fillLiquid": fill_liquid,
                        "moveable": spec.moveable,
                        "mass": spec.mass,
                        "axisAlignedBoundingBox": {
                            "center": pos_thor,
                            "size": {"x": float(hx * 2.0), "y": float(hz * 2.0), "z": float(hy * 2.0)},
                        },
                    }
                )

            agent_pos_thor = mujoco_to_ai2thor_pos(self._agent_camera_pos_mj(agent_id))
            metadata: Dict[str, Any] = {
                "lastAction": last_action,
                "lastActionSuccess": success,
                "errorMessage": error_message,
                "actionReturn": action_return,
                "sceneName": self.scene_name,
                "screenWidth": self.width,
                "screenHeight": self.height,
                "fov": self.fieldOfView,
                "agent": {
                    "position": agent_pos_thor,
                    "rotation": {"x": 0.0, "y": self._agent_yaw, "z": 0.0},
                    "cameraHorizon": self._agent_horizon,
                    "isStanding": self._is_standing,
                },
                "objects": objects_meta,
            }

            return Event(
                metadata=metadata,
                frame=rgb_frame,
                depth_frame=depth_frame,
                instance_segmentation_frame=seg_frame,
                instance_masks=instance_masks,
                instance_detections2D=instance_detections2d,
                third_party_camera_frames=third_party_frames,
            )
        finally:
            self._active_agent_id = prev_active

    def _render_and_build_event(
        self,
        last_action: str,
        success: bool,
        error_message: str,
        action_return: Any = None,
    ) -> Event:
        if self.agentCount == 1:
            return self._build_single_event(0, last_action, success, error_message, action_return)

        all_events = [
            self._build_single_event(
                i,
                last_action if i == self._active_agent_id else "Pass",
                success if i == self._active_agent_id else True,
                error_message if i == self._active_agent_id else "",
                action_return if i == self._active_agent_id else None,
            )
            for i in range(self.agentCount)
        ]
        primary = all_events[self._active_agent_id]
        return Event(
            metadata=primary.metadata,
            frame=primary.frame,
            depth_frame=primary.depth_frame,
            instance_segmentation_frame=primary.instance_segmentation_frame,
            instance_masks=primary.instance_masks,
            instance_detections2D=primary.instance_detections2D,
            third_party_camera_frames=primary.third_party_camera_frames,
            events=all_events,
        )
