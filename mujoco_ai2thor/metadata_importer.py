"""AI2-THOR runtime metadata JSON -> MuJoCo MJCF converter (Method 2).

Converts dumped `event.metadata` JSON from Unity AI2-THOR into a `SceneSpec`
with MuJoCo MJCF XML, preserving exact objectIds, world positions, AABBs,
semantic properties, and agent start pose.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from mujoco_ai2thor.assets import ASSET_CATALOG, AssetTemplate, build_asset_geoms
from mujoco_ai2thor.fbx_mesh import build_obj_mesh_cache
from mujoco_ai2thor.scenes import ObjectSpec, SceneSpec, _base_mjcf
from mujoco_ai2thor.unity_importer import _depenetrate_mjcf, _find_free_start_pos


def parse_metadata_json(
    json_path: Path,
    mesh_map: Optional[Dict[str, Path]] = None,
    assets_dir: Optional[Path] = None,
    mesh_cache_dir: Path = Path("imported_mjcf_meshes"),
) -> SceneSpec:
    """Parse a dumped AI2-THOR `event.metadata` JSON file into a `SceneSpec`."""
    if mesh_map is None:
        if assets_dir is not None and assets_dir.exists():
            mesh_map = build_obj_mesh_cache(assets_dir, mesh_cache_dir)
        elif mesh_cache_dir.exists():
            mesh_map = {p.stem: p for p in mesh_cache_dir.glob("*.obj") if p.stat().st_size > 0}
        else:
            mesh_map = {}

    data = json.loads(json_path.read_text(encoding="utf-8"))
    raw_objects: List[Dict[str, Any]] = data.get("objects", [])
    scene_name = str(data.get("sceneName") or json_path.stem)

    # Compute room bounds from object positions & AABBs
    xs: List[float] = []
    zs: List[float] = []
    for obj in raw_objects:
        pos = obj.get("position", {})
        if "x" in pos and "z" in pos:
            xs.append(float(pos["x"]))
            zs.append(float(pos["z"]))
    half_x = max(2.2, max((abs(v) for v in xs), default=2.5) + 0.6)
    half_y = max(2.2, max((abs(v) for v in zs), default=2.5) + 0.6)

    mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, agent_count=1)
    asset_el = mujoco_el.find("asset")
    objects: Dict[str, ObjectSpec] = {}
    type_counts: Dict[str, int] = {}
    entities_for_start: List[Dict[str, Any]] = []

    for obj in raw_objects:
        otype = str(obj.get("objectType", ""))
        oid = str(obj.get("objectId", ""))
        if not otype or otype.lower() in ("floor", "ceiling"):
            continue

        aabb = obj.get("axisAlignedBoundingBox") or {}
        center = aabb.get("center") or obj.get("position") or {"x": 0.0, "y": 0.0, "z": 0.0}
        size = aabb.get("size") or {"x": 0.2, "y": 0.2, "z": 0.2}

        cx = float(center.get("x", 0.0))
        cy = float(center.get("y", 0.0))
        cz = float(center.get("z", 0.0))
        sx_full = max(0.02, float(size.get("x", 0.2)))
        sy_full = max(0.02, float(size.get("y", 0.2)))
        sz_full = max(0.02, float(size.get("z", 0.2)))

        pos_mj = (cx, cz, cy)
        entities_for_start.append(
            {
                "pos_thor": np.array([cx, cy, cz], dtype=np.float64),
                "size_thor": np.array([sx_full, sy_full, sz_full], dtype=np.float64),
            }
        )

        tmpl: Optional[AssetTemplate] = ASSET_CATALOG.get(otype)
        if tmpl is None:
            # Fallback static box for unknown structural/prop types
            safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", oid or otype)
            ET.SubElement(
                worldbody,
                "geom",
                name=f"{safe_name}_{len(objects)}_geom",
                type="box",
                pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {pos_mj[2]:.4f}",
                size=f"{sx_full / 2.0:.4f} {sz_full / 2.0:.4f} {sy_full / 2.0:.4f}",
                rgba="0.80 0.80 0.78 1",
            )
            continue

        type_counts[otype] = type_counts.get(otype, 0) + 1
        idx = type_counts[otype]
        bname = f"{otype.lower()}_{idx}"
        pickupable = bool(obj.get("pickupable", tmpl.pickupable))

        if otype in mesh_map and asset_el is not None:
            mesh_name = f"mesh_{bname}"
            # Clamp pickupable mesh scales to sane bounds while preserving exact proportions for furniture
            if pickupable:
                msx = float(np.clip(sx_full, 0.02, 0.50))
                msy = float(np.clip(sy_full, 0.02, 0.50))
                msz = float(np.clip(sz_full, 0.02, 0.50))
            else:
                msx, msy, msz = sx_full, sy_full, sz_full
            ET.SubElement(
                asset_el,
                "mesh",
                name=mesh_name,
                file=str(mesh_map[otype].resolve()),
                scale=f"{msx:.4f} {msz:.4f} {msy:.4f}",
            )
            body_el = ET.SubElement(worldbody, "body", name=bname, pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {pos_mj[2]:.4f}")
            if pickupable:
                ET.SubElement(body_el, "freejoint", name=f"{bname}_fj")
            gname = f"{bname}_geom"
            g_attrs = {"name": gname, "type": "mesh", "mesh": mesh_name, "rgba": tmpl.rgba}
            if pickupable:
                g_attrs["mass"] = f"{float(obj.get('mass', tmpl.mass)):.4f}"
                g_attrs["friction"] = "0.85 0.01 0.001"
            ET.SubElement(body_el, "geom", **g_attrs)
            gnames = [gname]
            surface_z = pos_mj[2] + (msy / 2.0) if bool(obj.get("receptacle", tmpl.receptacle)) else None
        elif not pickupable:
            hx, hy, hz = max(0.02, sx_full / 2.0), max(0.02, sz_full / 2.0), max(0.02, sy_full / 2.0)
            if tmpl.shape in ("chair", "stool", "table", "door", "fridge", "stove", "sofa", "bed", "toilet", "tv", "lamp", "plant"):
                _, gnames = build_asset_geoms(
                    worldbody,
                    tmpl,
                    body_name=bname,
                    pos=pos_mj,
                    freejoint=False,
                    half_size_override=(hx, hy, hz),
                )
            else:
                body_el = ET.SubElement(worldbody, "body", name=bname, pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {pos_mj[2]:.4f}")
                gname = f"{bname}_geom"
                ET.SubElement(body_el, "geom", name=gname, type="box", size=f"{hx:.4f} {hy:.4f} {hz:.4f}", rgba=tmpl.rgba)
                gnames = [gname]
            surface_z = pos_mj[2] + hz if bool(obj.get("receptacle", tmpl.receptacle)) else None
        elif tmpl.shape == "box":
            hx = float(np.clip(sx_full / 2.0, 0.005, 0.25))
            hy = float(np.clip(sz_full / 2.0, 0.005, 0.25))
            hz = float(np.clip(sy_full / 2.0, 0.005, 0.25))
            body_el = ET.SubElement(worldbody, "body", name=bname, pos=f"{pos_mj[0]:.4f} {pos_mj[1]:.4f} {pos_mj[2]:.4f}")
            ET.SubElement(body_el, "freejoint", name=f"{bname}_fj")
            gname = f"{bname}_geom"
            ET.SubElement(
                body_el,
                "geom",
                name=gname,
                type="box",
                size=f"{hx:.4f} {hy:.4f} {hz:.4f}",
                rgba=tmpl.rgba,
                mass=f"{float(obj.get('mass', tmpl.mass)):.4f}",
                friction="0.85 0.01 0.001",
            )
            gnames = [gname]
            surface_z = pos_mj[2] + hz if bool(obj.get("receptacle", tmpl.receptacle)) else None
        else:
            _, gnames = build_asset_geoms(worldbody, tmpl, body_name=bname, pos=pos_mj, freejoint=True)
            surface_z = pos_mj[2] + tmpl.half_size[2] if bool(obj.get("receptacle", tmpl.receptacle)) else None

        final_oid = oid or f"{otype}|{cx:+06.2f}|{cy:+06.2f}|{cz:+06.2f}"
        if final_oid in objects:
            final_oid = f"{final_oid}_{idx}"

        objects[final_oid] = ObjectSpec(
            object_id=final_oid,
            object_type=otype,
            name=str(obj.get("name") or f"{otype}_{idx}"),
            body_name=bname,
            geom_names=gnames,
            pickupable=pickupable,
            openable=bool(obj.get("openable", tmpl.openable)),
            toggleable=bool(obj.get("toggleable", tmpl.toggleable)),
            receptacle=bool(obj.get("receptacle", tmpl.receptacle)),
            sliceable=bool(obj.get("sliceable", tmpl.sliceable)),
            cookable=bool(obj.get("cookable", tmpl.cookable)),
            breakable=bool(obj.get("breakable", tmpl.breakable)),
            dirtyable=bool(obj.get("dirtyable", tmpl.dirtyable)),
            can_fill_with_liquid=bool(obj.get("canFillWithLiquid", tmpl.can_fill_with_liquid)),
            moveable=bool(obj.get("moveable", tmpl.moveable)),
            salient_materials=tuple(obj.get("salientMaterials") or tmpl.salient_materials),
            mass=float(obj.get("mass", tmpl.mass)),
            surface_z=surface_z,
        )

    # Agent start pose from metadata if present, else free floor search
    agent_meta = data.get("agent") or {}
    if "position" in agent_meta:
        ap = agent_meta["position"]
        agent_start_mj = (float(ap.get("x", 0.0)), float(ap.get("z", 0.0)), 0.0)
        agent_yaw = float((agent_meta.get("rotation") or {}).get("y", 0.0))
        agent_horizon = float(agent_meta.get("cameraHorizon", 0.0))
    else:
        agent_start_mj = _find_free_start_pos(entities_for_start, half_x, half_y)
        agent_yaw = 0.0
        agent_horizon = 0.0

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
        agent_start_yaw=agent_yaw,
        agent_start_horizon=agent_horizon,
        objects=objects,
        xml=clean_xml,
    )
