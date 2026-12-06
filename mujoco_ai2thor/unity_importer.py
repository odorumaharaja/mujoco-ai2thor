"""Unity YAML (.unity, .prefab, .meta) parser and MuJoCo MJCF converter for AI2-THOR scenes.

Parses Unity text-serialized YAML scenes from `allenai/ai2thor` (`unity/Assets/Scenes/*.unity`
and `*.prefab`) without requiring the Unity Editor or `pyyaml`, resolves Transform hierarchies,
PrefabInstance modifications, and BoxCollider bounds, and emits MuJoCo MJCF XML + SceneSpec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from mujoco_ai2thor.assets import ASSET_CATALOG, build_asset_geoms
from mujoco_ai2thor.fbx_mesh import build_obj_mesh_cache, build_texture_cache, export_fbx_scene_by_material
from mujoco_ai2thor.scenes import ObjectSpec, SceneSpec, _base_mjcf, _format_object_id


_DOC_HEADER_RE = re.compile(r"^--- !u!(\d+) &(-?\d+)(?:\s+stripped)?\s*$")
_GUID_RE = re.compile(r"^\s*guid:\s*([0-9a-fA-F]{32})\s*$", re.MULTILINE)
_INLINE_DICT_RE = re.compile(r"^\{(.*)\}$")


@dataclass
class UnityTransform:
    file_id: str
    game_object_id: str
    local_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    local_rot: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))  # xyzw
    local_scale: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    father_id: str = "0"


@dataclass
class UnityPrefabInstance:
    file_id: str
    guid: str
    transform_parent_id: str = "0"
    modifications: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class UnityBoxCollider:
    game_object_id: str
    size: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    enabled: bool = True


def _parse_inline_dict(text: str) -> Dict[str, Any]:
    """Parse `{x: 1.0, y: 2.0}` style inline Unity YAML dicts."""
    m = _INLINE_DICT_RE.match(text.strip())
    if not m:
        return {}
    out: Dict[str, Any] = {}
    for part in m.group(1).split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = _parse_scalar(v.strip())
    return out


def _parse_scalar(val: str) -> Any:
    if val in ("", "~", "null"):
        return None
    if val.startswith("{") and val.endswith("}"):
        return _parse_inline_dict(val)
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        if "." in val or "e" in val.lower():
            return float(val)
        return int(val)
    except ValueError:
        return val


def _split_unity_yaml_docs(text: str) -> List[Tuple[int, str, bool, List[str]]]:
    """Split a Unity YAML file into (class_id, file_id, stripped, lines)."""
    docs: List[Tuple[int, str, bool, List[str]]] = []
    cur_class = -1
    cur_fid = ""
    cur_stripped = False
    cur_lines: List[str] = []

    for raw_line in text.splitlines():
        m = _DOC_HEADER_RE.match(raw_line)
        if m:
            if cur_class >= 0:
                docs.append((cur_class, cur_fid, cur_stripped, cur_lines))
            cur_class = int(m.group(1))
            cur_fid = m.group(2)
            cur_stripped = "stripped" in raw_line
            cur_lines = []
        elif cur_class >= 0:
            cur_lines.append(raw_line)

    if cur_class >= 0:
        docs.append((cur_class, cur_fid, cur_stripped, cur_lines))
    return docs


def _extract_vec3(lines: List[str], key: str, default: Tuple[float, float, float]) -> np.ndarray:
    prefix = f"{key}:"
    for line in lines:
        s = line.strip()
        if s.startswith(prefix):
            val = s[len(prefix) :].strip()
            d = _parse_inline_dict(val)
            if "x" in d and "y" in d and "z" in d:
                return np.array([float(d["x"]), float(d["y"]), float(d["z"])], dtype=np.float64)
    return np.array(default, dtype=np.float64)


def _extract_quat_xyzw(lines: List[str], key: str) -> np.ndarray:
    prefix = f"{key}:"
    for line in lines:
        s = line.strip()
        if s.startswith(prefix):
            val = s[len(prefix) :].strip()
            d = _parse_inline_dict(val)
            if all(k in d for k in ("x", "y", "z", "w")):
                return np.array([float(d["x"]), float(d["y"]), float(d["z"]), float(d["w"])], dtype=np.float64)
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _extract_field(lines: List[str], key: str, default: Any = None) -> Any:
    prefix = f"{key}:"
    for line in lines:
        s = line.strip()
        if s.startswith(prefix):
            return _parse_scalar(s[len(prefix) :].strip())
    return default


def _extract_file_id_ref(lines: List[str], key: str) -> str:
    val = _extract_field(lines, key)
    if isinstance(val, dict) and "fileID" in val:
        return str(val["fileID"])
    return "0"


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _trs_matrix(pos: np.ndarray, quat_xyzw: np.ndarray, scale: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    rot = _quat_xyzw_to_rotmat(quat_xyzw)
    mat[:3, :3] = rot * scale[np.newaxis, :]
    mat[:3, 3] = pos
    return mat


def index_unity_guids(assets_dir: Path) -> Dict[str, Path]:
    """Scan a Unity `Assets/` directory for `.meta` files and map GUID -> asset path."""
    guid_map: Dict[str, Path] = {}
    if not assets_dir.exists():
        return guid_map
    for meta_path in assets_dir.rglob("*.meta"):
        try:
            text = meta_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        m = _GUID_RE.search(text)
        if m:
            guid_map[m.group(1).lower()] = meta_path.with_suffix("")
    return guid_map


@dataclass
class _PrefabInfo:
    name: str
    object_type: Optional[str]
    box_size: np.ndarray
    box_center: np.ndarray
    root_go_id: str = ""


def _parse_prefab(prefab_path: Path) -> _PrefabInfo:
    text = prefab_path.read_text(encoding="utf-8", errors="ignore")
    docs = _split_unity_yaml_docs(text)
    name = prefab_path.stem
    obj_type: Optional[str] = None
    transforms: Dict[str, UnityTransform] = {}
    go_to_tr: Dict[str, str] = {}
    colliders_by_go: Dict[str, UnityBoxCollider] = {}
    colliders_by_fid: Dict[str, UnityBoxCollider] = {}
    bbox_fid = "0"
    root_go_id = ""

    for class_id, fid, stripped, lines in docs:
        if stripped:
            continue
        if class_id == 1:
            if not root_go_id:
                root_go_id = fid
            gname = _extract_field(lines, "m_Name")
            if isinstance(gname, str) and gname and name == prefab_path.stem:
                name = gname
        elif class_id == 4:
            go_id = _extract_file_id_ref(lines, "m_GameObject")
            transforms[fid] = UnityTransform(
                file_id=fid,
                game_object_id=go_id,
                local_pos=_extract_vec3(lines, "m_LocalPosition", (0.0, 0.0, 0.0)),
                local_rot=_extract_quat_xyzw(lines, "m_LocalRotation"),
                local_scale=_extract_vec3(lines, "m_LocalScale", (1.0, 1.0, 1.0)),
                father_id=_extract_file_id_ref(lines, "m_Father"),
            )
            if go_id != "0":
                go_to_tr[go_id] = fid
        elif class_id == 65:
            go_id = _extract_file_id_ref(lines, "m_GameObject")
            col = UnityBoxCollider(
                game_object_id=go_id,
                size=_extract_vec3(lines, "m_Size", (0.2, 0.2, 0.2)),
                center=_extract_vec3(lines, "m_Center", (0.0, 0.0, 0.0)),
                enabled=bool(_extract_field(lines, "m_Enabled", 1)),
            )
            colliders_by_fid[fid] = col
            colliders_by_go[go_id] = col
        elif class_id == 114:
            oid_str = _extract_field(lines, "objectID")
            if isinstance(oid_str, str) and "|" in oid_str and oid_str.split("|", 1)[0] in ASSET_CATALOG:
                obj_type = oid_str.split("|", 1)[0]
            else:
                t = _extract_field(lines, "Type") or _extract_field(lines, "objectType")
                if isinstance(t, str) and t in ASSET_CATALOG:
                    obj_type = t
            bfid = _extract_file_id_ref(lines, "BoundingBox")
            if bfid != "0":
                bbox_fid = bfid

    # Pick BoundingBox collider if specified, else first collider
    chosen_col: Optional[UnityBoxCollider] = None
    if bbox_fid != "0":
        chosen_col = colliders_by_go.get(bbox_fid) or colliders_by_fid.get(bbox_fid)
    if chosen_col is None and colliders_by_fid:
        chosen_col = next(iter(colliders_by_fid.values()))

    box_size = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    box_center = np.zeros(3, dtype=np.float64)
    if chosen_col is not None:
        # Accumulate internal prefab Transform scale from collider's GO up to root
        scale_acc = np.ones(3, dtype=np.float64)
        cur_tid = go_to_tr.get(chosen_col.game_object_id, "0")
        visited: set[str] = set()
        while cur_tid != "0" and cur_tid in transforms and cur_tid not in visited:
            visited.add(cur_tid)
            tr = transforms[cur_tid]
            scale_acc *= tr.local_scale
            cur_tid = tr.father_id
        box_size = chosen_col.size * np.abs(scale_acc)
        box_center = chosen_col.center * scale_acc

    if obj_type is None:
        obj_type = _infer_object_type(prefab_path.stem) or _infer_object_type(name)
    return _PrefabInfo(name=prefab_path.stem, object_type=obj_type, box_size=box_size, box_center=box_center, root_go_id=root_go_id)


_SKIP_NAME_RE = re.compile(
    r"^(col|rbcol|collider|trigger|boundingbox|visibilitycollider|receptacletrigger|"
    r"pointlight|spotlight|directionallight|reflectionprobe|camera|fpscontroller|"
    r"ceiling|roof|navmesh|occlusion)(?:[\s_\-\(\)0-9]*)$",
    re.IGNORECASE,
)


def _should_skip_entity(name: str) -> bool:
    low = name.strip().lower()
    if _SKIP_NAME_RE.match(low):
        return True
    for bad in ("boundingbox", "trigger", "visibilitycollider", "spotlight", "pointlight", "reflectionprobe", "doorhandle"):
        if bad in low:
            return True
    return False


_SYNONYMS: Dict[str, str] = {
    "bin": "GarbageCan",
    "trashcan": "GarbageCan",
    "papertowel": "PaperTowelRoll",
    "doorframe": "Door",
    "kitchenfaucet": "Faucet",
    "faucet": "Faucet",
    "shelvingunit": "ShelvingUnit",
    "stove": "Stove",
    "island": "CounterTop",
}


def _infer_object_type(name: str) -> Optional[str]:
    """Infer an AI2-THOR ASSET_CATALOG type using token-level & joined-token matching."""
    if _should_skip_entity(name):
        return None
    cleaned = re.sub(r"[\s_\-\(\)0-9]+$", "", name).strip()
    if cleaned in ASSET_CATALOG:
        return cleaned

    tokens = [t for t in re.split(r"[\s_\-\(\)0-9]+", name) if t]
    joined = "".join(tokens).lower()
    lower_map = {k.lower(): k for k in ASSET_CATALOG}

    if joined in lower_map:
        return lower_map[joined]
    if joined in _SYNONYMS:
        return _SYNONYMS[joined]
    for syn_k, syn_v in _SYNONYMS.items():
        if joined.startswith(syn_k):
            return syn_v

    for tok in tokens:
        if tok in ASSET_CATALOG:
            return tok
        tl = tok.lower()
        if tl in lower_map:
            return lower_map[tl]
        if tl in _SYNONYMS:
            return _SYNONYMS[tl]
    return None


def _parse_prefab_instance(file_id: str, lines: List[str]) -> UnityPrefabInstance:
    parent_id = "0"
    guid = ""
    mods: List[Dict[str, str]] = []
    cur_mod: Optional[Dict[str, str]] = None

    for raw in lines:
        s = raw.strip()
        if s.startswith("m_TransformParent:"):
            parent_id = _extract_file_id_ref([s], "m_TransformParent")
        elif s.startswith("m_SourcePrefab:"):
            d = _parse_inline_dict(s.split(":", 1)[1].strip())
            guid = str(d.get("guid", "")).lower()
        elif s.startswith("- target:"):
            if cur_mod is not None:
                mods.append(cur_mod)
            target_str = s.split(":", 1)[1].strip()
            if not guid:
                td = _parse_inline_dict(target_str)
                if "guid" in td:
                    guid = str(td["guid"]).lower()
            cur_mod = {"target": target_str}
        elif cur_mod is not None:
            if s.startswith("propertyPath:"):
                cur_mod["propertyPath"] = s.split(":", 1)[1].strip()
            elif s.startswith("value:"):
                cur_mod["value"] = s.split(":", 1)[1].strip()
            elif s.startswith("m_RemovedComponents:") or s.startswith("m_RemovedGameObjects:"):
                mods.append(cur_mod)
                cur_mod = None
    if cur_mod is not None:
        mods.append(cur_mod)

    return UnityPrefabInstance(file_id=file_id, guid=guid, transform_parent_id=parent_id, modifications=mods)


def parse_unity_scene(
    scene_path: Path,
    assets_dir: Optional[Path] = None,
    guid_map: Optional[Dict[str, Path]] = None,
    mesh_map: Optional[Dict[str, Path]] = None,
    mesh_cache_dir: Path = Path("imported_mjcf_meshes"),
) -> SceneSpec:
    """Parse a Unity `.unity` scene file into a `SceneSpec` with MuJoCo MJCF XML."""
    text = scene_path.read_text(encoding="utf-8", errors="ignore")
    docs = _split_unity_yaml_docs(text)

    if guid_map is None and assets_dir is not None:
        guid_map = index_unity_guids(assets_dir)
    guid_map = guid_map or {}
    if mesh_map is None:
        if assets_dir is not None and assets_dir.exists():
            mesh_map = build_obj_mesh_cache(assets_dir, mesh_cache_dir)
        elif mesh_cache_dir.exists():
            mesh_map = {p.stem: p for p in mesh_cache_dir.glob("*.obj") if p.stat().st_size > 0}
        else:
            mesh_map = {}
    prefab_cache: Dict[Path, _PrefabInfo] = {}

    game_objects: Dict[str, Dict[str, Any]] = {}
    transforms: Dict[str, UnityTransform] = {}
    go_to_transform: Dict[str, str] = {}
    colliders: Dict[str, UnityBoxCollider] = {}
    all_colliders_by_go: Dict[str, UnityBoxCollider] = {}
    colliders_by_fid: Dict[str, UnityBoxCollider] = {}
    mono_types: Dict[str, str] = {}
    mono_object_ids: Dict[str, str] = {}
    mono_bboxes: Dict[str, str] = {}
    prefab_instances: Dict[str, UnityPrefabInstance] = {}

    for class_id, fid, stripped, lines in docs:
        if class_id == 1001:
            prefab_instances[fid] = _parse_prefab_instance(fid, lines)
            continue
        if stripped:
            continue
        if class_id == 1:
            game_objects[fid] = {
                "name": str(_extract_field(lines, "m_Name", f"Object_{fid}")),
                "active": bool(_extract_field(lines, "m_IsActive", 1)),
            }
        elif class_id == 4:
            go_id = _extract_file_id_ref(lines, "m_GameObject")
            transforms[fid] = UnityTransform(
                file_id=fid,
                game_object_id=go_id,
                local_pos=_extract_vec3(lines, "m_LocalPosition", (0.0, 0.0, 0.0)),
                local_rot=_extract_quat_xyzw(lines, "m_LocalRotation"),
                local_scale=_extract_vec3(lines, "m_LocalScale", (1.0, 1.0, 1.0)),
                father_id=_extract_file_id_ref(lines, "m_Father"),
            )
            if go_id != "0":
                go_to_transform[go_id] = fid
        elif class_id == 65:
            go_id = _extract_file_id_ref(lines, "m_GameObject")
            is_trigger = bool(_extract_field(lines, "m_IsTrigger", 0))
            col_obj = UnityBoxCollider(
                game_object_id=go_id,
                size=_extract_vec3(lines, "m_Size", (0.2, 0.2, 0.2)),
                center=_extract_vec3(lines, "m_Center", (0.0, 0.0, 0.0)),
                enabled=bool(_extract_field(lines, "m_Enabled", 1)),
            )
            colliders_by_fid[fid] = col_obj
            all_colliders_by_go[go_id] = col_obj
            if not is_trigger:
                colliders[go_id] = col_obj
        elif class_id == 114:
            go_id = _extract_file_id_ref(lines, "m_GameObject")
            oid_str = _extract_field(lines, "objectID")
            if isinstance(oid_str, str) and "|" in oid_str:
                mono_object_ids[go_id] = oid_str
                mono_types[go_id] = oid_str.split("|", 1)[0]
            else:
                t = _extract_field(lines, "Type") or _extract_field(lines, "objectType")
                if isinstance(t, str) and t:
                    mono_types[go_id] = t
            bbox_fid = _extract_file_id_ref(lines, "BoundingBox")
            if bbox_fid != "0":
                mono_bboxes[go_id] = bbox_fid

    # Cache world transform resolver
    world_cache: Dict[str, np.ndarray] = {}

    def get_world_mat(tid: str, visiting: Optional[set[str]] = None) -> np.ndarray:
        if tid in world_cache:
            return world_cache[tid]
        if tid == "0" or tid not in transforms:
            return np.eye(4, dtype=np.float64)
        visiting = visiting or set()
        if tid in visiting:
            return np.eye(4, dtype=np.float64)
        visiting.add(tid)
        tr = transforms[tid]
        local_m = _trs_matrix(tr.local_pos, tr.local_rot, tr.local_scale)
        parent_m = get_world_mat(tr.father_id, visiting) if tr.father_id != "0" else np.eye(4, dtype=np.float64)
        world_m = parent_m @ local_m
        world_cache[tid] = world_m
        return world_m

    def is_world_active(tid: str, visiting: Optional[set[str]] = None) -> bool:
        if tid == "0" or tid not in transforms:
            return True
        visiting = visiting or set()
        if tid in visiting:
            return True
        visiting.add(tid)
        tr = transforms[tid]
        go = game_objects.get(tr.game_object_id)
        if go is not None and not go["active"]:
            return False
        return is_world_active(tr.father_id, visiting) if tr.father_id != "0" else True

    # Collect entities (regular GameObjects + PrefabInstances)
    has_sim_objs = len(mono_object_ids) > 0 or len(mono_types) > 0
    entities: List[Dict[str, Any]] = []
    for tid, tr in transforms.items():
        go = game_objects.get(tr.game_object_id)
        if not go or not is_world_active(tid) or _should_skip_entity(go["name"]):
            continue
        wmat = get_world_mat(tid)
        col = colliders.get(tr.game_object_id)
        col_wmat = wmat
        # Prefer explicit SimObjPhysics BoundingBox collider if present (may point to GameObject or BoxCollider)
        bbox_fid = mono_bboxes.get(tr.game_object_id)
        if bbox_fid and (bbox_fid in all_colliders_by_go or bbox_fid in colliders_by_fid):
            col = all_colliders_by_go.get(bbox_fid) or colliders_by_fid[bbox_fid]
            bbox_tid = go_to_transform.get(col.game_object_id)
            if bbox_tid:
                col_wmat = get_world_mat(bbox_tid)
        elif col is not None and not col.enabled:
            continue

        # Apply BoxCollider m_Center in collider's local space before world transform
        local_center = col.center if col is not None else np.zeros(3, dtype=np.float64)
        pos_thor = (col_wmat @ np.array([local_center[0], local_center[1], local_center[2], 1.0], dtype=np.float64))[:3]
        world_scale = np.array([np.linalg.norm(col_wmat[:3, 0]), np.linalg.norm(col_wmat[:3, 1]), np.linalg.norm(col_wmat[:3, 2])], dtype=np.float64)
        size_thor = col.size * world_scale if col else None
        if has_sim_objs:
            # In real AI2-THOR scenes, only GameObjects with SimObjPhysics (MonoBehaviour) are interactive objects,
            # except structural DoorFrame/Door and standalone Stove meshes.
            otype = mono_types.get(tr.game_object_id)
            if otype is None and "door" in go["name"].lower():
                otype = "Door"
            elif otype is None and go["name"].lower() == "stove":
                # Keep the floor-standing stove matching StoveBurner positions (avoid duplicate roof/mirror nodes)
                if not any(e["object_type"] == "Stove" and np.linalg.norm(e["pos_thor"] - pos_thor) < 0.5 for e in entities):
                    if pos_thor[1] < 0.5 and pos_thor[2] < 0.0:
                        otype = "Stove"
        else:
            otype = mono_types.get(tr.game_object_id) or _infer_object_type(go["name"])
        if otype not in ASSET_CATALOG:
            otype = None
        low_name = go["name"].lower()
        # Skip Floor_* boxes since _base_mjcf already provides the plane floor at z=0
        if low_name.startswith("floor"):
            continue
        is_struct = "wall" in low_name
        if otype is None and not is_struct:
            continue
        entities.append(
            {
                "name": go["name"],
                "object_type": otype,
                "object_id_override": mono_object_ids.get(tr.game_object_id),
                "pos_thor": pos_thor,
                "size_thor": size_thor if size_thor is not None else np.array([0.2, 0.2, 0.2]),
                "has_collider": col is not None,
                "is_structure": is_struct,
            }
        )

    for pid, pinst in prefab_instances.items():
        p_path = guid_map.get(pinst.guid)
        if p_path and p_path.exists():
            if p_path not in prefab_cache:
                prefab_cache[p_path] = _parse_prefab(p_path)
            pinfo = prefab_cache[p_path]
        else:
            pinfo = _PrefabInfo(name=f"Prefab_{pid}", object_type=None, box_size=np.array([0.2, 0.2, 0.2]), box_center=np.zeros(3))

        lpos = np.zeros(3, dtype=np.float64)
        lrot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        lscale = np.ones(3, dtype=np.float64)
        pname = pinfo.name
        active = True
        for mod in pinst.modifications:
            pp = mod.get("propertyPath", "")
            val = _parse_scalar(mod.get("value", ""))
            if pp == "m_LocalPosition.x" and isinstance(val, (int, float)):
                lpos[0] = float(val)
            elif pp == "m_LocalPosition.y" and isinstance(val, (int, float)):
                lpos[1] = float(val)
            elif pp == "m_LocalPosition.z" and isinstance(val, (int, float)):
                lpos[2] = float(val)
            elif pp == "m_LocalRotation.x" and isinstance(val, (int, float)):
                lrot[0] = float(val)
            elif pp == "m_LocalRotation.y" and isinstance(val, (int, float)):
                lrot[1] = float(val)
            elif pp == "m_LocalRotation.z" and isinstance(val, (int, float)):
                lrot[2] = float(val)
            elif pp == "m_LocalRotation.w" and isinstance(val, (int, float)):
                lrot[3] = float(val)
            elif pp == "m_LocalScale.x" and isinstance(val, (int, float)):
                lscale[0] = float(val)
            elif pp == "m_LocalScale.y" and isinstance(val, (int, float)):
                lscale[1] = float(val)
            elif pp == "m_LocalScale.z" and isinstance(val, (int, float)):
                lscale[2] = float(val)
            elif pp == "m_Name" and isinstance(val, str):
                pname = val
            elif pp == "m_IsActive" and isinstance(val, (int, bool)):
                # Only deactivate the prefab if m_IsActive targets the prefab's root GameObject
                # (child lights/water streams like Microwave interior light or Faucet water may be inactive).
                target_str = str(mod.get("target", ""))
                if not pinfo.root_go_id or f"fileID: {pinfo.root_go_id}" in target_str:
                    active = bool(val)

        if not active or not is_world_active(pinst.transform_parent_id) or _should_skip_entity(pname):
            continue
        parent_m = get_world_mat(pinst.transform_parent_id)
        wmat = parent_m @ _trs_matrix(lpos, lrot, lscale)
        pos_thor = (wmat @ np.array([pinfo.box_center[0], pinfo.box_center[1], pinfo.box_center[2], 1.0], dtype=np.float64))[:3]
        world_scale = np.array([np.linalg.norm(wmat[:3, 0]), np.linalg.norm(wmat[:3, 1]), np.linalg.norm(wmat[:3, 2])], dtype=np.float64)
        otype = pinfo.object_type or _infer_object_type(pname)
        low_p = pname.lower()
        if low_p.startswith("floor"):
            continue
        is_p_struct = "wall" in low_p or "door" in low_p
        if otype is None and not is_p_struct:
            continue
        entities.append(
            {
                "name": pname,
                "object_type": otype,
                "pos_thor": pos_thor,
                "size_thor": pinfo.box_size * world_scale,
                "has_collider": True,
                "is_structure": is_p_struct,
            }
        )

    # Determine room bounds from entities
    xs = [float(e["pos_thor"][0]) for e in entities] or [-2.5, 2.5]
    zs = [float(e["pos_thor"][2]) for e in entities] or [-2.5, 2.5]
    half_x = max(2.0, max(abs(min(xs)), abs(max(xs))) + 0.5)
    half_y = max(2.0, max(abs(min(zs)), abs(max(zs))) + 0.5)

    scene_name = scene_path.stem.replace("_physics", "")
    mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, agent_count=1)
    asset_el = mujoco_el.find("asset")

    # Check if exact 3D scene architecture FBX exists (e.g. Scenes/SourceFiles_physics/FloorPlan1_physics.fbx)
    tex_map: Dict[str, Path] = {}
    if assets_dir is not None and asset_el is not None:
        tex_map = build_texture_cache(assets_dir, mesh_cache_dir / "textures")
        # Replace default checker floor with real AI2-THOR wood floor texture if available
        if "floormat" in tex_map:
            for t_el in asset_el.findall("texture"):
                if t_el.get("name") == "floor_tex":
                    t_el.attrib.pop("builtin", None)
                    t_el.attrib.pop("rgb1", None)
                    t_el.attrib.pop("rgb2", None)
                    t_el.attrib.pop("width", None)
                    t_el.attrib.pop("height", None)
                    t_el.set("file", str(tex_map["floormat"].resolve()))
            for m_el in asset_el.findall("material"):
                if m_el.get("name") == "floor_mat":
                    m_el.set("texrepeat", "4 4")
                    m_el.set("reflectance", "0.08")
        if "book" in tex_map:
            ET.SubElement(asset_el, "texture", name="tex_book", type="2d", file=str(tex_map["book"].resolve()))
            ET.SubElement(
                asset_el,
                "material",
                name="mat_book",
                texture="tex_book",
                texuniform="true",
                texrepeat="2 2",
                rgba="1 1 1 1",
            )
        for tkey, tpath in tex_map.items():
            if tkey.startswith("obj_"):
                ET.SubElement(asset_el, "texture", name=f"tex_{tkey}", type="2d", file=str(tpath.resolve()))
                ET.SubElement(
                    asset_el,
                    "material",
                    name=f"mat_{tkey}",
                    texture=f"tex_{tkey}",
                    rgba="1 1 1 1",
                )

    has_arch_fbx = False
    if assets_dir is not None and asset_el is not None:
        arch_fbx = assets_dir / "Scenes" / "SourceFiles_physics" / f"{scene_name}_physics.fbx"
        if arch_fbx.exists():
            arch_meshes = export_fbx_scene_by_material(arch_fbx, mesh_cache_dir / "arch", scene_name)
            if arch_meshes:
                has_arch_fbx = True
                for wname in ("wall_north", "wall_south", "wall_east", "wall_west"):
                    for g in worldbody.findall("geom"):
                        if g.get("name") == wname:
                            g.attrib.pop("material", None)
                            g.set("rgba", "0 0 0 0")
                for mat_name, obj_p, rgba in arch_meshes:
                    safe_m = re.sub(r"[^a-zA-Z0-9_]", "_", mat_name)
                    m_asset_name = f"arch_{scene_name}_{safe_m}"
                    ET.SubElement(asset_el, "mesh", name=m_asset_name, file=str(obj_p.resolve()), inertia="shell")
                    g_attrs = {
                        "name": f"{m_asset_name}_geom",
                        "type": "mesh",
                        "mesh": m_asset_name,
                        "contype": "0",
                        "conaffinity": "0",
                    }
                    mat_key = mat_name.lower()
                    if mat_key in tex_map:
                        tex_name = f"tex_{safe_m}"
                        mat_xml_name = f"mat_{safe_m}"
                        ET.SubElement(asset_el, "texture", name=tex_name, type="2d", file=str(tex_map[mat_key].resolve()))
                        ET.SubElement(
                            asset_el,
                            "material",
                            name=mat_xml_name,
                            texture=tex_name,
                            texuniform="true",
                            texrepeat="2 2",
                            rgba="1 1 1 1",
                        )
                        g_attrs["material"] = mat_xml_name
                    else:
                        g_attrs["rgba"] = rgba
                    ET.SubElement(worldbody, "geom", **g_attrs)

    objects: Dict[str, ObjectSpec] = {}
    type_counts: Dict[str, int] = {}
    struct_idx = 0

    # Pre-compute AABBs of closed receptacles (Cabinet, Drawer, Fridge, Microwave) so items stored inside them
    # remain neatly enclosed instead of being ejected onto the ceiling/fridge roof by contact depenetration.
    closed_boxes: List[Tuple[float, float, float, float, float, float]] = []
    sink_pos_mj: Optional[Tuple[float, float, float]] = None
    burner_positions_mj: List[Tuple[float, float, float]] = []
    for ent in entities:
        ot = ent["object_type"]
        pt = ent["pos_thor"]
        pm = (float(pt[0]), float(pt[2]), float(pt[1]))
        if ot == "Sink" and sink_pos_mj is None:
            sink_pos_mj = pm
        elif ot == "StoveBurner":
            burner_positions_mj.append(pm)
        if ot in ("Cabinet", "Drawer", "Fridge", "Microwave") and ent.get("has_collider"):
            hx, hy, hz = [float(np.clip((float(v) / 100.0 if float(v) > 5.0 else float(v)) / 2.0, 0.04, 1.5)) for v in ent["size_thor"]]
            # MuJoCo half-extents: (hx, hz, hy)
            closed_boxes.append((pm[0] - hx - 0.04, pm[0] + hx + 0.04, pm[1] - hz - 0.04, pm[1] + hz + 0.04, pm[2] - hy - 0.04, pm[2] + hy + 0.04))

    def _is_inside_closed_receptacle(p: Tuple[float, float, float]) -> bool:
        return any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z0 <= p[2] <= z1 for x0, x1, y0, y1, z0, z1 in closed_boxes)

    for ent in entities:
        pos_thor = ent["pos_thor"]
        pos_mj = (float(pos_thor[0]), float(pos_thor[2]), float(pos_thor[1]))
        otype = ent["object_type"]
        if ent["is_structure"] or otype is None:
            struct_idx += 1
            sx, sy, sz = [max(0.02, float(v) / 2.0) for v in ent["size_thor"]]
            bname = re.sub(r"[^a-zA-Z0-9_]", "_", ent["name"])
            ET.SubElement(
                worldbody,
                "geom",
                name=f"{bname}_s{struct_idx}_geom",
                type="box",
                pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {pos_mj[2]:.4f}",
                size=f"{sx:.4f} {sz:.4f} {sy:.4f}",
                rgba="0 0 0 0" if has_arch_fbx else "0.85 0.84 0.80 1",
            )
            continue

        tmpl = ASSET_CATALOG[otype]
        type_counts[otype] = type_counts.get(otype, 0) + 1
        idx = type_counts[otype]
        bname = f"{otype.lower()}_{idx}"
        jnt_name: Optional[str] = None
        open_range: Tuple[float, float] = (0.0, 1.45)
        # When 3D arch FBX is loaded, render fixed architectural fixtures as invisible colliders so FBX visuals shine
        is_arch_fixture = has_arch_fbx and otype in ("CounterTop", "Cabinet", "Drawer", "Window", "Door", "Sink", "StoveBurner", "StoveKnob")
        if is_arch_fixture:
            if not ent.get("has_collider"):
                continue
            sx, sy, sz = [max(0.02, float(v) / 2.0) for v in ent["size_thor"]]
            # Unity BoundingBox (m_Enabled=0) extends above the visual FBX countertop/sink surface;
            # align solid collider top flush with the FBX countertop (or basin floor for Sink).
            if otype == "Sink":
                col_z = pos_mj[2] - sy - 0.14
            elif otype in ("CounterTop", "StoveBurner"):
                col_z = pos_mj[2] - sy - 0.045
            else:
                col_z = pos_mj[2]
            body_el = ET.SubElement(worldbody, "body", name=bname, pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {col_z:.4f}")
            gname = f"{bname}_geom"
            ET.SubElement(body_el, "geom", name=gname, type="box", size=f"{sx:.4f} {sz:.4f} {sy:.4f}", rgba="0 0 0 0")
            gnames = [gname]
            if otype == "Cabinet":
                # Articulated hinged cabinet door (hidden alpha=0 while closed to avoid z-fighting with FBX)
                jnt_name = f"{bname}_jnt"
                open_range = (0.0, 1.50)
                if abs(pos_mj[0]) > abs(pos_mj[1]):
                    # West-wall cabinet facing +X
                    hinge_pos = f"{sx:.4f} {-sz:.4f} 0"
                    door_pos = f"0 {sz:.4f} 0"
                    door_size = f"0.015 {sz:.4f} {sy * 0.92:.4f}"
                    handle_pos = f"0.025 {sz * 1.65:.4f} 0"
                    axis = "0 0 -1"
                else:
                    # South-wall cabinet facing +Y
                    hinge_pos = f"{-sx:.4f} {sz:.4f} 0"
                    door_pos = f"{sx:.4f} 0 0"
                    door_size = f"{sx:.4f} 0.015 {sy * 0.92:.4f}"
                    handle_pos = f"{sx * 1.65:.4f} 0.025 0"
                    axis = "0 0 1"
                door_b = ET.SubElement(body_el, "body", name=f"{bname}_door", pos=hinge_pos)
                ET.SubElement(door_b, "joint", name=jnt_name, type="hinge", axis=axis, range="-1.65 1.65")
                dg = f"{bname}_door_geom"
                ET.SubElement(door_b, "geom", name=dg, type="box", pos=door_pos, size=door_size, rgba="0.93 0.93 0.91 0", contype="0", conaffinity="0")
                hg = f"{bname}_door_handle"
                ET.SubElement(door_b, "geom", name=hg, type="capsule", pos=handle_pos, size="0.008 0.05", rgba="0.72 0.74 0.78 0", contype="0", conaffinity="0")
                gnames.extend([dg, hg])
            elif otype == "Drawer":
                # Articulated sliding drawer front (hidden alpha=0 while closed)
                jnt_name = f"{bname}_jnt"
                open_range = (0.0, 0.28)
                slide_axis = "1 0 0" if abs(pos_mj[0]) > abs(pos_mj[1]) else "0 1 0"
                slide_b = ET.SubElement(body_el, "body", name=f"{bname}_slide", pos="0 0 0")
                ET.SubElement(slide_b, "joint", name=jnt_name, type="slide", axis=slide_axis, range="0 0.35")
                dg = f"{bname}_door_geom"
                ET.SubElement(slide_b, "geom", name=dg, type="box", size=f"{sx * 0.95:.4f} {sz * 0.95:.4f} {sy * 0.85:.4f}", rgba="0.91 0.91 0.89 0", contype="0", conaffinity="0")
                gnames.append(dg)
            elif otype == "StoveKnob":
                # Rotating stove knob + glowing gas burner flame ring on the paired StoveBurner
                jnt_name = f"{bname}_jnt"
                open_range = (0.0, 1.57)
                knob_b = ET.SubElement(body_el, "body", name=f"{bname}_knob", pos="0 0 0")
                ET.SubElement(knob_b, "joint", name=jnt_name, type="hinge", axis="0 1 0", range="0 1.60")
                kg = f"{bname}_knob_geom"
                ET.SubElement(knob_b, "geom", name=kg, type="cylinder", euler="1.5708 0 0", size="0.022 0.015", rgba="0.16 0.16 0.18 1", contype="0", conaffinity="0")
                tg = f"{bname}_knob_tick"
                ET.SubElement(knob_b, "geom", name=tg, type="box", pos="0 0.018 0.012", size="0.004 0.004 0.010", rgba="0.95 0.95 0.95 1", contype="0", conaffinity="0")
                gnames.extend([kg, tg])
                if burner_positions_mj:
                    bpos = burner_positions_mj[(idx - 1) % len(burner_positions_mj)]
                    bx = bpos[0] - pos_mj[0]
                    by = bpos[1] - pos_mj[1]
                    bz = bpos[2] - col_z + 0.026
                    # Multi-jet gas burner flame ring (blue-cyan inner jets + orange-yellow tips)
                    for fi in range(12):
                        ang = fi * (2.0 * math.pi / 12.0)
                        rad = 0.048 if fi % 2 == 0 else 0.056
                        fx = bx + rad * math.cos(ang)
                        fy = by + rad * math.sin(ang)
                        fz = bz + (0.004 if fi % 2 == 0 else 0.010)
                        fg = f"{bname}_toggle_fx_{fi}"
                        col = "0.18 0.68 1.0 0" if fi % 2 == 0 else "1.0 0.50 0.08 0"
                        ET.SubElement(
                            body_el,
                            "geom",
                            name=fg,
                            type="capsule",
                            pos=f"{fx:.4f} {fy:.4f} {fz:.4f}",
                            size="0.008 0.012" if fi % 2 == 0 else "0.006 0.014",
                            rgba=col,
                            contype="0",
                            conaffinity="0",
                        )
                        gnames.append(fg)
            surface_z = col_z + sy if tmpl.receptacle else None
        elif otype in mesh_map and asset_el is not None and otype not in ("CounterTop", "Cabinet", "Drawer", "Window", "Door"):
            mesh_name = f"mesh_{bname}"
            sx_f, sy_f, sz_f = [float(v) for v in ent["size_thor"]]
            if tmpl.pickupable:
                if otype == "Statue" and max(sx_f, sy_f, sz_f) <= 0.21:
                    msx, msy, msz = 0.194, 0.142, 0.381
                else:
                    msx = float(np.clip(sx_f, 0.02, 0.50))
                    msy = float(np.clip(sy_f, 0.02, 0.50))
                    msz = float(np.clip(sz_f, 0.02, 0.50))
            elif not ent.get("has_collider") or (otype == "Stool" and max(sx_f, sy_f, sz_f) < 0.25) or (otype == "Stove" and max(sx_f, sy_f, sz_f) < 0.40):
                # Fall back to canonical dimensions when prefab collider wasn't exposed in scene YAML
                if otype == "Stool":
                    msx, msy, msz = 0.588, 0.754, 0.386
                elif otype == "Stove":
                    msx, msy, msz = 0.850, 0.934, 0.625
                else:
                    hx, hy, hz = tmpl.half_size
                    msx, msy, msz = max(0.04, hx * 2.0), max(0.04, hz * 2.0), max(0.04, hy * 2.0)
            else:
                msx, msy, msz = [
                    float(np.clip(v / 100.0 if v > 5.0 else v, 0.04, 3.0))
                    for v in (sx_f, sy_f, sz_f)
                ]
                # Guard against multi-part furniture whose single-shelf/lid/kickplate collider under-reports height
                if otype == "ShelvingUnit" and msy < 0.80:
                    msx, msy, msz = max(msx, 0.90), 1.488, max(msz, 0.46)
                elif otype == "Stove" and (msy < 0.70 or msz < 0.40):
                    msx, msy, msz = 0.850, 0.934, 0.625
                elif otype == "GarbageCan" and msy < 0.35:
                    msy = 0.55
                elif otype == "Dishwasher" and msy < 0.60:
                    msx, msy, msz = 0.62, 0.85, 0.62
                elif otype == "Microwave" and max(msx, msy, msz) < 0.35:
                    msx, msy, msz = 0.60, 0.35, 0.40
                elif otype == "HousePlant":
                    msx, msy, msz = float(np.clip(msx, 0.25, 0.40)), float(np.clip(msy, 0.30, 0.48)), float(np.clip(msz, 0.25, 0.40))
                elif otype == "Faucet" and msy < 0.15:
                    # Gooseneck kitchen faucet canonical dimensions (width=0.08m, height=0.36m, spout reach=0.22m)
                    msx, msy, msz = 0.08, 0.36, 0.22
            is_flat_vase = otype == "Vase" and (msy < 0.10 or "flat" in ent["name"].lower()) and "VaseFlat" in mesh_map
            mesh_file = mesh_map["VaseFlat"] if is_flat_vase else mesh_map[otype]
            ET.SubElement(
                asset_el,
                "mesh",
                name=mesh_name,
                file=str(mesh_file.resolve()),
                scale=f"{msx:.4f} {msz:.4f} {msy:.4f}",
            )
            # Bottom-pivoted floor furniture (e.g. Stool, Stove, ShelvingUnit at z≈0) needs centered mesh lifted by msy/2
            body_x, body_y = pos_mj[0], pos_mj[1]
            if otype == "Stove":
                # Stove kickplate collider sits near front edge; center body back against the wall under the burners
                body_y = pos_mj[1] - 0.32
                body_z = msy / 2.0
            elif otype == "ShelvingUnit":
                # Stand A-frame shelving unit flush on the z=0 floor so shelf planks align with Unity object heights
                body_z = msy / 2.0
            elif otype == "HousePlant" and 0.95 < pos_mj[2] < 1.35:
                # Rest potted plant flush on the 0.90m kitchen countertop
                body_z = 0.90 + msy / 2.0
            elif otype == "Statue" and pos_mj[2] < 0.22:
                # Lift horizontal hand statue so its bottom sits flush on the bottom shelf (0.170m)
                body_z = 0.170 + msy / 2.0 + 0.005
            elif otype == "Faucet" and pos_mj[2] < 0.0 and sink_pos_mj is not None:
                # Snap faucet with unresolved stripped parent transform flush onto the back rim of the sink
                body_x = sink_pos_mj[0] - 0.24
                body_y = sink_pos_mj[1]
                body_z = 0.90 + msy / 2.0 - 0.01
            elif not tmpl.pickupable and pos_mj[2] < msy * 0.35:
                body_z = pos_mj[2] + msy / 2.0
            else:
                body_z = pos_mj[2]
            is_enclosed = tmpl.pickupable and _is_inside_closed_receptacle((body_x, body_y, body_z))
            body_attrs = {"name": bname, "pos": f"{body_x:.4f} {body_y:.4f} {body_z:.4f}"}
            if otype in ("Stool", "Statue"):
                # Align rectangular bar stool parallel to island, and horizontal hand statue along shelf X axis
                body_attrs["quat"] = "0.7071 0 0 0.7071"
            elif otype == "Faucet":
                # Rotate gooseneck spout to curve forward (+X) over the recessed sink basin
                body_attrs["quat"] = "0.7071 0 0 -0.7071"
            body_el = ET.SubElement(worldbody, "body", **body_attrs)
            if tmpl.pickupable and not is_enclosed:
                ET.SubElement(body_el, "freejoint", name=f"{bname}_fj")
            gname = f"{bname}_geom"
            g_attrs = {"name": gname, "type": "mesh", "mesh": mesh_name}
            obj_tex_key = f"obj_{otype.lower()}"
            if otype == "Book" and "book" in tex_map:
                g_attrs["material"] = "mat_book"
            elif obj_tex_key in tex_map:
                g_attrs["material"] = f"mat_{obj_tex_key}"
            elif is_flat_vase:
                g_attrs["rgba"] = "0.82 0.14 0.14 1"
            elif otype == "Vase":
                g_attrs["rgba"] = "0.74 0.76 0.78 0.85"
            elif otype == "Statue":
                g_attrs["rgba"] = "0.78 0.80 0.82 1"
            elif otype == "CoffeeMachine":
                g_attrs["rgba"] = "0.30 0.42 0.68 1"
            elif otype == "Toaster":
                g_attrs["rgba"] = "0.45 0.12 0.12 1"
            elif otype == "Bottle":
                g_attrs["rgba"] = "0.72 0.74 0.76 1"
            elif otype == "Mug":
                g_attrs["rgba"] = "0.92 0.92 0.92 1"
            else:
                g_attrs["rgba"] = tmpl.rgba
            if otype == "ShelvingUnit" or is_enclosed:
                # Visual A-frame mesh & items stored inside closed cabinets/fridge must not collide/eject
                g_attrs["contype"] = "0"
                g_attrs["conaffinity"] = "0"
            if tmpl.pickupable and not is_enclosed:
                g_attrs["mass"] = f"{tmpl.mass:.4f}"
                g_attrs["friction"] = "0.85 0.01 0.001"
            ET.SubElement(body_el, "geom", **g_attrs)
            gnames = [gname]
            if otype == "ShelvingUnit":
                # Add thin horizontal shelf colliders whose tops match shelving_units_grp.fbx[1..3] (0.170m, 0.551m, 0.880m)
                for si, sz_off in enumerate((-0.584, -0.203, 0.126)):
                    sg = f"{bname}_shelf_{si}"
                    ET.SubElement(
                        body_el,
                        "geom",
                        name=sg,
                        type="box",
                        pos=f"0 0 {sz_off:.3f}",
                        size=f"{msx * 0.46:.4f} {msz * 0.44:.4f} 0.010",
                        rgba="0 0 0 0",
                    )
                    gnames.append(sg)
            elif otype == "Fridge":
                # Hinged refrigerator front door (+X face) + interior shelves (revealed while Fridge opens)
                jnt_name = f"{bname}_jnt"
                open_range = (0.0, 1.55)
                door_b = ET.SubElement(body_el, "body", name=f"{bname}_door", pos=f"{msx * 0.48:.4f} {msz * 0.48:.4f} 0")
                ET.SubElement(door_b, "joint", name=jnt_name, type="hinge", axis="0 0 1", range="0 1.65")
                dg = f"{bname}_door_geom"
                ET.SubElement(door_b, "geom", name=dg, type="box", pos=f"0 {-msz * 0.48:.4f} 0", size=f"0.025 {msz * 0.48:.4f} {msy * 0.48:.4f}", rgba="0.90 0.92 0.94 0", contype="0", conaffinity="0")
                hg = f"{bname}_door_handle"
                ET.SubElement(door_b, "geom", name=hg, type="capsule", pos=f"0.045 {-msz * 0.85:.4f} 0.12", size="0.012 0.14", rgba="0.68 0.70 0.74 0", contype="0", conaffinity="0")
                gnames.extend([dg, hg])
                # White interior shelves so items inside (e.g. Egg) are clearly visible when door opens
                for si, sz_off in enumerate((-0.20, 0.08, 0.36)):
                    sg = f"{bname}_open_fx_shelf_{si}"
                    ET.SubElement(body_el, "geom", name=sg, type="box", pos=f"0 0 {sz_off:.3f}", size=f"{msx * 0.40:.4f} {msz * 0.42:.4f} 0.010", rgba="0.92 0.96 1.0 0", contype="0", conaffinity="0")
                    gnames.append(sg)
            elif otype == "Microwave":
                # Hinged microwave door (+Y face) + warm amber interior glow when toggled ON
                jnt_name = f"{bname}_jnt"
                open_range = (0.0, 1.50)
                door_b = ET.SubElement(body_el, "body", name=f"{bname}_door", pos=f"{-msx * 0.46:.4f} {msz * 0.50:.4f} 0")
                ET.SubElement(door_b, "joint", name=jnt_name, type="hinge", axis="0 0 1", range="0 1.65")
                dg = f"{bname}_door_geom"
                ET.SubElement(door_b, "geom", name=dg, type="box", pos=f"{msx * 0.36:.4f} 0 0", size=f"{msx * 0.36:.4f} 0.016 {msy * 0.42:.4f}", rgba="0.18 0.19 0.22 0", contype="0", conaffinity="0")
                hg = f"{bname}_door_handle"
                ET.SubElement(door_b, "geom", name=hg, type="capsule", pos=f"{msx * 0.68:.4f} 0.032 0", size="0.008 0.07", rgba="0.72 0.74 0.78 0", contype="0", conaffinity="0")
                fg = f"{bname}_toggle_fx"
                ET.SubElement(body_el, "geom", name=fg, type="box", pos=f"-0.04 {msz * 0.505:.4f} 0", size=f"{msx * 0.28:.4f} 0.008 {msy * 0.28:.4f}", rgba="1.0 0.82 0.22 0", contype="0", conaffinity="0")
                gnames.extend([dg, hg, fg])
            elif otype == "Faucet":
                # Translucent blue water stream aligned directly to measured Faucet.obj nozzle tip (-0.025, 0.105, -0.005)
                fg = f"{bname}_toggle_fx"
                ET.SubElement(body_el, "geom", name=fg, type="cylinder", pos="-0.025 0.105 -0.163", size="0.009 0.158", rgba="0.30 0.72 0.98 0", contype="0", conaffinity="0")
                gnames.append(fg)
            surface_z = body_z + (msy / 2.0) if tmpl.receptacle else None
        elif not tmpl.pickupable and ent.get("has_collider"):
            # Use multi-geom asset visuals scaled to actual Unity BoxCollider dimensions
            # (some prefab sub-colliders are authored in centimeters, e.g. >5.0)
            sx, sy, sz = [
                float(np.clip((float(v) / 100.0 if float(v) > 5.0 else float(v)) / 2.0, 0.02, 1.5))
                for v in ent["size_thor"]
            ]
            if tmpl.shape in ("chair", "stool", "table", "door", "fridge", "stove", "sofa", "bed", "toilet", "tv", "lamp", "plant"):
                _, gnames = build_asset_geoms(
                    worldbody,
                    tmpl,
                    body_name=bname,
                    pos=pos_mj,
                    freejoint=False,
                    half_size_override=(sx, sz, sy),
                )
            else:
                body_el = ET.SubElement(worldbody, "body", name=bname, pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {pos_mj[2]:.4f}")
                gname = f"{bname}_geom"
                ET.SubElement(body_el, "geom", name=gname, type="box", size=f"{sx:.4f} {sz:.4f} {sy:.4f}", rgba=tmpl.rgba)
                gnames = [gname]
            surface_z = pos_mj[2] + sy if tmpl.receptacle else None
        elif tmpl.pickupable and tmpl.shape == "box" and ent.get("has_collider"):
            # Use actual Unity BoxCollider dimensions (clamped to sane bounds) so stacked items don't interpenetrate
            sx, sy, sz = [float(np.clip(float(v) / 2.0, 0.005, 0.25)) for v in ent["size_thor"]]
            in_sink_basin = (
                sink_pos_mj is not None
                and abs(pos_mj[0] - sink_pos_mj[0]) < 0.28
                and abs(pos_mj[1] - sink_pos_mj[1]) < 0.44
                and pos_mj[2] < 0.88
            )
            box_z = pos_mj[2]
            body_el = ET.SubElement(worldbody, "body", name=bname, pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {box_z:.4f}")
            if not in_sink_basin:
                ET.SubElement(body_el, "freejoint", name=f"{bname}_fj")
            gname = f"{bname}_geom"
            g_attrs = {
                "name": gname,
                "type": "box",
                "size": f"{sx:.4f} {sz:.4f} {sy:.4f}",
                "rgba": tmpl.rgba,
            }
            if in_sink_basin:
                # Countertop collider spans over the sink opening; keep basin items resting flush on the sink floor
                g_attrs["contype"] = "0"
                g_attrs["conaffinity"] = "0"
            else:
                g_attrs["mass"] = f"{tmpl.mass:.4f}"
                g_attrs["friction"] = "0.85 0.01 0.001"
            ET.SubElement(body_el, "geom", **g_attrs)
            gnames = [gname]
            if otype == "DishSponge":
                # Add green scrubbing pad on top of yellow sponge (matching AI2-THOR DishSponge)
                pad_name = f"{bname}_pad"
                ET.SubElement(
                    body_el,
                    "geom",
                    name=pad_name,
                    type="box",
                    pos=f"0 0 {sy * 0.85:.4f}",
                    size=f"{sx:.4f} {sz:.4f} {max(0.003, sy * 0.28):.4f}",
                    rgba="0.14 0.56 0.18 1",
                    contype="0",
                    conaffinity="0",
                )
                gnames.append(pad_name)
            surface_z = box_z + sy if tmpl.receptacle else None
        else:
            _, gnames = build_asset_geoms(worldbody, tmpl, body_name=bname, pos=pos_mj, freejoint=tmpl.pickupable)
            surface_z = pos_mj[2] + tmpl.half_size[2] if tmpl.receptacle else None
        oid = ent.get("object_id_override") or _format_object_id(otype, pos_mj)
        if oid in objects:
            oid = f"{oid}_{idx}"
        objects[oid] = ObjectSpec(
            object_id=oid,
            object_type=tmpl.object_type,
            name=f"{tmpl.object_type}_{idx}",
            body_name=bname,
            geom_names=gnames,
            pickupable=tmpl.pickupable,
            openable=tmpl.openable,
            toggleable=tmpl.toggleable,
            receptacle=tmpl.receptacle,
            sliceable=tmpl.sliceable,
            cookable=tmpl.cookable,
            breakable=tmpl.breakable,
            dirtyable=tmpl.dirtyable,
            can_fill_with_liquid=tmpl.can_fill_with_liquid,
            moveable=tmpl.moveable,
            salient_materials=tmpl.salient_materials,
            mass=tmpl.mass,
            joint_name=jnt_name,
            open_range=open_range,
            surface_z=surface_z,
        )

    # Pick a collision-free agent start position in open floor space
    agent_start_mj = _find_free_start_pos(entities, half_x, half_y)
    # Also update robot_base initial pos in XML to match agent_start_mj
    for b in worldbody.findall("body"):
        if b.get("name") == "robot_base":
            b.set("pos", f"{agent_start_mj[0]:.3f} {agent_start_mj[1]:.3f} 0.0")
            break

    ET.indent(mujoco_el, space="  ")
    raw_xml = ET.tostring(mujoco_el, encoding="unicode") + "\n"
    clean_xml = _depenetrate_mjcf(raw_xml)
    return SceneSpec(
        scene_name=scene_name,
        room_bounds=(-half_x, half_x, -half_y, half_y),
        agent_start_pos=agent_start_mj,
        agent_start_yaw=0.0,
        agent_start_horizon=0.0,
        objects=objects,
        xml=clean_xml,
    )


def _find_free_start_pos(entities: List[Dict[str, Any]], half_x: float, half_y: float) -> Tuple[float, float, float]:
    """Find a free floor (x, y, 0.0) in MuJoCo coordinates clear of static furniture."""
    obstacles: List[Tuple[float, float, float, float]] = []
    for ent in entities:
        pt = ent["pos_thor"]
        sz = ent["size_thor"]
        if float(pt[1]) < 1.3:  # Below head height
            hx = max(0.15, float(sz[0]) / 2.0) + 0.30
            hy = max(0.15, float(sz[2]) / 2.0) + 0.30
            obstacles.append((float(pt[0]), float(pt[2]), hx, hy))

    for r in (0.0, 0.5, 1.0, 1.5, 2.0):
        for ang_deg in range(0, 360, 30):
            ang = math.radians(ang_deg)
            cx = r * math.cos(ang)
            cy = r * math.sin(ang)
            if abs(cx) > half_x - 0.5 or abs(cy) > half_y - 0.5:
                continue
            if not any(abs(cx - ox) < hx and abs(cy - oy) < hy for ox, oy, hx, hy in obstacles):
                return (round(cx, 2), round(cy, 2), 0.0)
    return (0.0, 0.0, 0.0)


def _depenetrate_mjcf(xml: str, max_iters: int = 25) -> str:
    """Resolve initial freejoint contact penetrations so imported scenes settle without exploding."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Map body_id -> freejoint qpos address
    body_fj_qadr: Dict[int, int] = {}
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            bid = int(model.jnt_bodyid[jid])
            body_fj_qadr[bid] = int(model.jnt_qposadr[jid])

    if not body_fj_qadr:
        return xml

    for _ in range(max_iters):
        mujoco.mj_forward(model, data)
        lifts: Dict[int, float] = {}
        for i in range(data.ncon):
            c = data.contact[i]
            if c.dist >= -0.0015:
                continue
            b1 = int(model.geom_bodyid[c.geom1])
            b2 = int(model.geom_bodyid[c.geom2])
            f1 = b1 in body_fj_qadr
            f2 = b2 in body_fj_qadr
            if not (f1 or f2):
                continue
            # Lift the freejoint body (or the higher one if both are freejoints)
            if f1 and f2:
                z1 = float(data.xpos[b1][2])
                z2 = float(data.xpos[b2][2])
                target_b = b1 if z1 >= z2 else b2
            else:
                target_b = b1 if f1 else b2
            needed = float(-c.dist + 0.002)
            if needed > lifts.get(target_b, 0.0):
                lifts[target_b] = needed
        if not lifts:
            break
        for bid, dz in lifts.items():
            qadr = body_fj_qadr[bid]
            data.qpos[qadr + 2] += dz

    # Write adjusted Z positions back into XML
    root = ET.fromstring(xml)
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body_el in worldbody.findall("body"):
            bname = body_el.get("name")
            if not bname:
                continue
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid in body_fj_qadr:
                qadr = body_fj_qadr[bid]
                px, py, pz = data.qpos[qadr : qadr + 3]
                body_el.set("pos", f"{px:.4f} {py:.4f} {pz:.4f}")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def export_unity_scene_to_mjcf(
    scene_path: Path,
    out_xml: Path,
    assets_dir: Optional[Path] = None,
) -> SceneSpec:
    """Parse a `.unity` scene and write the compiled MJCF XML to `out_xml`."""
    spec = parse_unity_scene(scene_path, assets_dir=assets_dir)
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(spec.xml, encoding="utf-8")
    return spec
