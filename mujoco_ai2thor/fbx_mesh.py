"""Pure-Python Kaydara Binary FBX -> Wavefront OBJ extractor for AI2-THOR 3D assets.

Extracts 3D triangle meshes from `allenai/ai2thor/unity/Assets/` (`.fbx` files under
`Resources/`, `Physics/SimObjsPhysics/`, and `Prefabs/SourceFiles/`), converts them
from Y-up to MuJoCo Z-up, centers and normalizes them to unit bounding-box [-0.5, 0.5]^3,
and exports `.obj` files that MuJoCo `<mesh>` can load with per-instance `scale`.
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple
import zlib

import numpy as np


# Mapping from AI2-THOR objectType -> search keywords / relative FBX filename stems
_OBJECT_FBX_HINTS: Dict[str, Tuple[str, ...]] = {
    "AlarmClock": ("alarm_clocks_grp.fbx", "AlarmClock1.fbx"),
    "Apple": ("apples_mesh_grp.fbx",),
    "AppleSliced": ("apples_slices_mesh_grp.fbx",),
    "ArmChair": ("ArmChair", "couches_grp.fbx"),
    "Bed": ("beds_grp.fbx",),
    "Book": ("books_grp.fbx", "HaS_books_grp.fbx"),
    "Bottle": ("bottles_grp.fbx",),
    "Bowl": ("bowls_grp.fbx", "HaS_bowls_grp.fbx"),
    "Box": ("HaS_boxes_grp.fbx",),
    "Bread": ("bread_grp.fbx",),
    "ButterKnife": ("butterKnife.fbx", "Knife1.fbx"),
    "CellPhone": ("cellphones_grp.fbx",),
    "Chair": ("chairs_grp.fbx",),
    "CoffeeMachine": ("coffee_machines_grp.fbx",),
    "CoffeeTable": ("CoffeeTable1.fbx", "side_tables_grp.fbx"),
    "Cup": ("cups_grp.fbx",),
    "Desk": ("Table.fbx", "dining_tables_grp.fbx"),
    "DeskLamp": ("desk_lamps_grp.fbx",),
    "DiningTable": ("dining_tables_grp.fbx", "Table.fbx"),
    "Dishwasher": ("Dishwasher.fbx",),
    "Dresser": ("dressers_grp.fbx",),
    "Egg": ("eggs_grp.fbx",),
    "EggCracked": ("fried_eggs_grp.fbx",),
    "Faucet": ("faucets_grp.fbx", "SinkTap.fbx"),
    "Fork": ("Fork1.fbx", "RoboTHOR_forks_grp.fbx"),
    "Fridge": ("fridges_grp.fbx", "ruifridge_grp.fbx"),
    "GarbageCan": ("bins_grp.fbx",),
    "HousePlant": ("HousePlant1.fbx", "HousePlant2.fbx"),
    "Kettle": ("kettles_grp.fbx",),
    "Knife": ("Knife1.fbx",),
    "Laptop": ("laptops_grp.fbx",),
    "Lettuce": ("lettuce_grp.fbx",),
    "LightSwitch": ("light_switches_grp.fbx",),
    "Microwave": ("microwaves_grp.fbx", "Microwave1.fbx"),
    "Mug": ("mugs_grp.fbx",),
    "Pan": ("pans_grp.fbx",),
    "PaperTowelRoll": ("paper_towels_grp.fbx",),
    "Plate": ("plates_grp.fbx",),
    "Pot": ("pots_grp.fbx",),
    "Potato": ("potatoes_grp.fbx",),
    "RemoteControl": ("Remotes.fbx",),
    "SaltShaker": ("RoboTHOR_salt_pepper_shakers_grp.fbx",),
    "PepperShaker": ("RoboTHOR_salt_pepper_shakers_grp.fbx",),
    "ShelvingUnit": ("shelving_units_grp.fbx",),
    "SideTable": ("side_tables_grp.fbx", "SideTable1.fbx"),
    "Sink": ("sinks_grp.fbx", "PedistalSink.fbx"),
    "SoapBottle": ("soap_bottles_grp.fbx",),
    "Sofa": ("sofas_grp.fbx", "couches_grp.fbx"),
    "Spatula": ("spatulas_grp.fbx",),
    "Spoon": ("Spoon.fbx",),
    "Statue": ("statues_grp.fbx", "Statue1.fbx"),
    "Stool": ("stools_grp.fbx",),
    "Stove": ("ovens_grp.fbx", "StoveBase1.fbx"),
    "Television": ("televisions_grp.fbx", "Televisions.fbx"),
    "TissueBox": ("TissueBox1.fbx",),
    "Toaster": ("Toaster1.fbx", "toasters_grp.fbx"),
    "Toilet": ("Toilet1_done.fbx",),
    "ToiletPaper": ("ToiletpaperRoll1.fbx",),
    "Tomato": ("tomatoes_grp.fbx",),
    "Vase": ("vases_grp.fbx", "Vase1.fbx"),
    "VaseFlat": ("vases_grp.fbx",),
    "Watch": ("Watch1.fbx",),
    "WineBottle": ("wine_bottles_grp.fbx", "bottles_grp.fbx"),
}


def read_fbx_geometries_with_uvs(
    fbx_path: Path,
) -> List[Tuple[np.ndarray, List[Tuple[int, int, int]], Optional[np.ndarray], Optional[List[Tuple[int, int, int]]]]]:
    """Extract (verts, tris, uvs_or_None, uv_tris_or_None) from a Kaydara Binary FBX file (v7xxx)."""
    data = fbx_path.read_bytes()
    if not data.startswith(b"Kaydara FBX Binary"):
        return []
    ver = struct.unpack_from("<I", data, 23)[0]
    hdr_fmt = "<QQQB" if ver >= 7500 else "<IIIB"
    hdr_sz = struct.calcsize(hdr_fmt)
    null_sz = 25 if ver >= 7500 else 13

    def read_prop(pos: int) -> Tuple[object, int]:
        t = chr(data[pos])
        pos += 1
        if t == "Y":
            return struct.unpack_from("<h", data, pos)[0], pos + 2
        if t == "C":
            return data[pos] != 0, pos + 1
        if t == "I":
            return struct.unpack_from("<i", data, pos)[0], pos + 4
        if t == "F":
            return struct.unpack_from("<f", data, pos)[0], pos + 4
        if t == "D":
            return struct.unpack_from("<d", data, pos)[0], pos + 8
        if t == "L":
            return struct.unpack_from("<q", data, pos)[0], pos + 8
        if t in ("S", "R"):
            n = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            return data[pos : pos + n], pos + n
        if t in ("d", "f", "i", "l", "b"):
            alen, enc, clen = struct.unpack_from("<III", data, pos)
            pos += 12
            raw = data[pos : pos + clen]
            pos += clen
            if enc == 1:
                raw = zlib.decompress(raw)
            fmt_ch = {"d": "d", "f": "f", "i": "i", "l": "q", "b": "B"}[t]
            return struct.unpack_from(f"<{alen}{fmt_ch}", raw), pos
        raise ValueError(f"Unsupported FBX property type: {t}")

    geoms: List[Tuple[np.ndarray, List[Tuple[int, int, int]], Optional[np.ndarray], Optional[List[Tuple[int, int, int]]]]] = []

    def walk(pos: int, end_limit: int) -> int:
        while pos + null_sz <= end_limit:
            end_off, nprops, _, nlen = struct.unpack_from(hdr_fmt, data, pos)
            if end_off == 0:
                return pos + null_sz
            name = data[pos + hdr_sz : pos + hdr_sz + nlen].decode("utf-8", "ignore")
            ppos = pos + hdr_sz + nlen
            for _ in range(nprops):
                _, ppos = read_prop(ppos)
            if name == "Geometry":
                verts_raw = None
                idx_raw = None
                uv_raw = None
                uv_idx_raw = None
                uv_map = "ByPolygonVertex"
                uv_ref = "IndexToDirect"
                cpos = ppos
                while cpos + null_sz <= end_off:
                    ce, cn, _, cnl = struct.unpack_from(hdr_fmt, data, cpos)
                    if ce == 0:
                        break
                    cname = data[cpos + hdr_sz : cpos + hdr_sz + cnl].decode("utf-8", "ignore")
                    cppos = cpos + hdr_sz + cnl
                    cprops = []
                    for _ in range(cn):
                        cv, cppos = read_prop(cppos)
                        cprops.append(cv)
                    if cname == "Vertices" and cprops:
                        verts_raw = cprops[0]
                    elif cname == "PolygonVertexIndex" and cprops:
                        idx_raw = cprops[0]
                    elif cname == "LayerElementUV" and uv_raw is None:
                        sp = cppos
                        while sp + null_sz <= ce:
                            se, sn, _, snl = struct.unpack_from(hdr_fmt, data, sp)
                            if se == 0:
                                break
                            sname = data[sp + hdr_sz : sp + hdr_sz + snl].decode("utf-8", "ignore")
                            sppos = sp + hdr_sz + snl
                            sprops = []
                            for _ in range(sn):
                                sv, sppos = read_prop(sppos)
                                sprops.append(sv)
                            if sname == "UV" and sprops:
                                uv_raw = sprops[0]
                            elif sname == "UVIndex" and sprops:
                                uv_idx_raw = sprops[0]
                            elif sname == "MappingInformationType" and sprops:
                                uv_map = sprops[0].decode("utf-8", "ignore") if isinstance(sprops[0], bytes) else str(sprops[0])
                            elif sname == "ReferenceInformationType" and sprops:
                                uv_ref = sprops[0].decode("utf-8", "ignore") if isinstance(sprops[0], bytes) else str(sprops[0])
                            sp = se
                    cpos = ce
                if verts_raw is not None and idx_raw is not None and len(verts_raw) >= 9:
                    verts = np.asarray(verts_raw, dtype=np.float64).reshape(-1, 3)
                    uvs = np.asarray(uv_raw, dtype=np.float64).reshape(-1, 2) if (uv_raw is not None and len(uv_raw) >= 2) else None
                    n_uv = len(uvs) if uvs is not None else 0
                    tris: List[Tuple[int, int, int]] = []
                    uv_tris: List[Tuple[int, int, int]] = []
                    poly: List[int] = []
                    poly_uv: List[int] = []
                    for pv_i, raw_i in enumerate(idx_raw):
                        vi = int(-raw_i - 1) if raw_i < 0 else int(raw_i)
                        poly.append(vi)
                        if uvs is not None:
                            if uv_map == "ByPolygonVertex":
                                ui = int(uv_idx_raw[pv_i]) if (uv_ref == "IndexToDirect" and uv_idx_raw is not None and pv_i < len(uv_idx_raw)) else pv_i
                            else:
                                ui = int(uv_idx_raw[vi]) if (uv_ref == "IndexToDirect" and uv_idx_raw is not None and vi < len(uv_idx_raw)) else vi
                            poly_uv.append(ui if 0 <= ui < n_uv else 0)
                        if raw_i < 0:
                            if len(poly) >= 3:
                                for k in range(1, len(poly) - 1):
                                    tris.append((poly[0], poly[k], poly[k + 1]))
                                    if uvs is not None:
                                        uv_tris.append((poly_uv[0], poly_uv[k], poly_uv[k + 1]))
                            poly = []
                            poly_uv = []
                    if tris:
                        geoms.append((verts, tris, uvs, uv_tris if uvs is not None else None))
            elif name == "Objects":
                walk(ppos, end_off)
            pos = end_off
        return pos

    walk(27, len(data))
    return geoms


def read_fbx_geometries(fbx_path: Path) -> List[Tuple[np.ndarray, List[Tuple[int, int, int]]]]:
    """Extract (vertices_Nx3, triangles) from a Kaydara Binary FBX file (v7xxx)."""
    return [(v, t) for v, t, _, _ in read_fbx_geometries_with_uvs(fbx_path)]


def _fbx_trs_matrix(
    t: Tuple[float, float, float],
    r: Tuple[float, float, float],
    s: Tuple[float, float, float],
) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _fbx_euler_xyz_mat(r[0], r[1], r[2]) @ np.diag(np.array(s, dtype=np.float64))
    m[:3, 3] = np.array(t, dtype=np.float64)
    return m


def _read_fbx_transformed_geoms(fbx_path: Path) -> List[Tuple[np.ndarray, List[Tuple[int, int, int]]]]:
    """Extract all geometries with their FBX Model world transforms applied."""
    data = fbx_path.read_bytes()
    if not data.startswith(b"Kaydara FBX Binary"):
        return []
    ver = struct.unpack_from("<I", data, 23)[0]
    hdr_fmt = "<QQQB" if ver >= 7500 else "<IIIB"
    hdr_sz = struct.calcsize(hdr_fmt)
    null_sz = 25 if ver >= 7500 else 13

    def read_prop(pos: int) -> Tuple[object, int]:
        t = chr(data[pos])
        pos += 1
        if t == "Y":
            return struct.unpack_from("<h", data, pos)[0], pos + 2
        if t == "C":
            return data[pos] != 0, pos + 1
        if t == "I":
            return struct.unpack_from("<i", data, pos)[0], pos + 4
        if t == "F":
            return struct.unpack_from("<f", data, pos)[0], pos + 4
        if t == "D":
            return struct.unpack_from("<d", data, pos)[0], pos + 8
        if t == "L":
            return struct.unpack_from("<q", data, pos)[0], pos + 8
        if t in ("S", "R"):
            n = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            return data[pos : pos + n], pos + n
        if t in ("d", "f", "i", "l", "b"):
            alen, enc, clen = struct.unpack_from("<III", data, pos)
            pos += 12
            raw = data[pos : pos + clen]
            pos += clen
            if enc == 1:
                raw = zlib.decompress(raw)
            fmt_ch = {"d": "d", "f": "f", "i": "i", "l": "q", "b": "B"}[t]
            return struct.unpack_from(f"<{alen}{fmt_ch}", raw), pos
        raise ValueError(f"Unsupported FBX property type: {t}")

    def read_node_header(pos: int) -> Tuple[int, int, int, str, int]:
        end_off, nprops, plen, nlen = struct.unpack_from(hdr_fmt, data, pos)
        pos += hdr_sz
        name = data[pos : pos + nlen].decode("ascii", errors="ignore")
        pos += nlen
        return end_off, nprops, plen, name, pos

    geoms: Dict[int, Tuple[np.ndarray, List[Tuple[int, int, int]]]] = {}
    models: Dict[int, Dict[str, Tuple[float, float, float]]] = {}
    geom_to_model: Dict[int, int] = {}
    model_parent: Dict[int, int] = {}

    def walk(pos: int, limit: int) -> None:
        while pos + hdr_sz <= limit:
            end_off, nprops, plen, name, ppos = read_node_header(pos)
            if end_off == 0:
                break
            props = []
            cp = ppos
            for _ in range(nprops):
                v, cp = read_prop(cp)
                props.append(v)
            cpos = ppos + plen
            if name == "Objects":
                walk(cpos, end_off - null_sz)
            elif name == "Geometry" and props:
                gid = int(props[0])
                verts_raw = None
                idx_raw = None
                sp = cpos
                while sp + hdr_sz <= end_off - null_sz:
                    se, sn, spl, sname, spp = read_node_header(sp)
                    if se == 0:
                        break
                    if sname == "Vertices" and sn >= 1:
                        verts_raw, _ = read_prop(spp)
                    elif sname == "PolygonVertexIndex" and sn >= 1:
                        idx_raw, _ = read_prop(spp)
                    sp = se
                if verts_raw and idx_raw:
                    verts = np.array(verts_raw, dtype=np.float64).reshape(-1, 3)
                    tris: List[Tuple[int, int, int]] = []
                    poly: List[int] = []
                    for raw_i in idx_raw:
                        if raw_i < 0:
                            poly.append(int(-raw_i - 1))
                            if len(poly) >= 3:
                                for k in range(1, len(poly) - 1):
                                    tris.append((poly[0], poly[k], poly[k + 1]))
                            poly = []
                        else:
                            poly.append(int(raw_i))
                    if tris:
                        geoms[gid] = (verts, tris)
            elif name == "Model" and props:
                mid = int(props[0])
                tr: Dict[str, Tuple[float, float, float]] = {
                    "t": (0.0, 0.0, 0.0),
                    "r": (0.0, 0.0, 0.0),
                    "s": (1.0, 1.0, 1.0),
                }
                sp = cpos
                while sp + hdr_sz <= end_off - null_sz:
                    se, sn, spl, sname, spp = read_node_header(sp)
                    if se == 0:
                        break
                    if sname == "Properties70":
                        pp = spp + spl
                        while pp + hdr_sz <= se - null_sz:
                            pe, pn, ppl, pname, ppp = read_node_header(pp)
                            if pe == 0:
                                break
                            if pname == "P" and pn >= 7:
                                pvals = []
                                cur = ppp
                                for _ in range(pn):
                                    pv, cur = read_prop(cur)
                                    pvals.append(pv)
                                key = pvals[0].decode("ascii", errors="ignore") if isinstance(pvals[0], bytes) else str(pvals[0])
                                if key == "Lcl Translation":
                                    tr["t"] = (float(pvals[4]), float(pvals[5]), float(pvals[6]))
                                elif key == "Lcl Rotation":
                                    tr["r"] = (float(pvals[4]), float(pvals[5]), float(pvals[6]))
                                elif key == "Lcl Scaling":
                                    tr["s"] = (float(pvals[4]), float(pvals[5]), float(pvals[6]))
                            pp = pe
                    sp = se
                models[mid] = tr
            elif name == "Connections":
                sp = cpos
                while sp + hdr_sz <= end_off - null_sz:
                    se, sn, spl, sname, spp = read_node_header(sp)
                    if se == 0:
                        break
                    if sname == "C" and sn >= 3:
                        cvals = []
                        cur = spp
                        for _ in range(sn):
                            cv, cur = read_prop(cur)
                            cvals.append(cv)
                        src_id, dst_id = int(cvals[1]), int(cvals[2])
                        if src_id in geoms and dst_id in models:
                            geom_to_model[src_id] = dst_id
                        elif src_id in models and dst_id in models:
                            model_parent[src_id] = dst_id
                    sp = se
            pos = end_off

    walk(27, len(data))

    def get_mat(mid: int, seen: Optional[set[int]] = None) -> np.ndarray:
        if mid == 0 or mid not in models:
            return np.eye(4, dtype=np.float64)
        seen = seen or set()
        if mid in seen:
            return np.eye(4, dtype=np.float64)
        seen.add(mid)
        tr = models[mid]
        m = _fbx_trs_matrix(tr["t"], tr["r"], tr["s"])
        pid = model_parent.get(mid, 0)
        return get_mat(pid, seen) @ m if pid else m

    out: List[Tuple[np.ndarray, List[Tuple[int, int, int]]]] = []
    for gid, (verts, tris) in geoms.items():
        mid = geom_to_model.get(gid, 0)
        wmat = get_mat(mid)
        vh = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float64)])
        vw = (vh @ wmat.T)[:, :3]
        if float(np.linalg.det(wmat[:3, :3])) < 0.0:
            tris = [(a, c, b) for a, b, c in tris]
        out.append((vw, tris))
    return out


def export_fbx_to_unit_obj(fbx_path: Path, out_obj: Path, geom_index: int = 0, merge_all: bool = False) -> bool:
    """Extract Geometry (and UV coordinates when available) from `fbx_path`, normalize to [-0.5, 0.5]^3, and write OBJ.

    When `merge_all=True` (for multi-part single-object FBX files like `HousePlant1.fbx`),
    all submeshes are transformed by their FBX Model hierarchy and combined before normalizing.
    """
    uvs: Optional[np.ndarray] = None
    uv_tris: Optional[List[Tuple[int, int, int]]] = None
    if merge_all:
        geoms = _read_fbx_transformed_geoms(fbx_path)
        if not geoms:
            return False
        if len(geoms) > 1:
            v_chunks: List[np.ndarray] = []
            tris: List[Tuple[int, int, int]] = []
            voff = 0
            for gv, gt in geoms:
                v_chunks.append(gv)
                tris.extend((a + voff, b + voff, c + voff) for a, b, c in gt)
                voff += len(gv)
            verts = np.vstack(v_chunks)
        else:
            verts, tris = geoms[0]
    else:
        geoms_uv = read_fbx_geometries_with_uvs(fbx_path)
        if not geoms_uv:
            return False
        verts, tris, uvs, uv_tris = geoms_uv[min(geom_index, len(geoms_uv) - 1)]
    # FBX / Unity Y-up -> MuJoCo Z-up: (x, y, z) -> (x, z, y)
    verts_mj = verts[:, [0, 2, 1]].copy()

    vmin = verts_mj.min(axis=0)
    vmax = verts_mj.max(axis=0)
    center = (vmin + vmax) * 0.5
    extents = np.maximum(vmax - vmin, 1e-5)
    verts_norm = (verts_mj - center) / extents

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Extracted from {fbx_path.name}\n"]
    for v in verts_norm:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    if uvs is not None and uv_tris is not None and len(uv_tris) == len(tris):
        for u in uvs:
            lines.append(f"vt {u[0]:.6f} {u[1]:.6f}\n")
        # Swapping Y and Z (det = -1) flips handedness; reverse triangle winding to keep outward normals.
        for (a, b, c), (ua, ub, uc) in zip(tris, uv_tris):
            lines.append(f"f {a + 1}/{ua + 1} {c + 1}/{uc + 1} {b + 1}/{ub + 1}\n")
    else:
        for a, b, c in tris:
            lines.append(f"f {a + 1} {c + 1} {b + 1}\n")
    out_obj.write_text("".join(lines), encoding="utf-8")
    return True


_OBJECT_FBX_GEOM_INDEX: Dict[str, int] = {
    # stools_grp.fbx[0] is a round stool; [1] is the rectangular bar stool used in iTHOR kitchens
    "Stool": 1,
    # paper_towels_grp.fbx[0] is the inner tube; [1] is the full paper towel roll
    "PaperTowelRoll": 1,
    # statues_grp.fbx[3] is the horizontal hand sculpture (Hand_Statue_1)
    "Statue": 3,
    # vases_grp.fbx[4] is upright open vase (Vase_Open_3); [3] is flat lidded vase (Vase_Flat_2)
    "Vase": 4,
    "VaseFlat": 3,
}


def build_obj_mesh_cache(assets_dir: Path, cache_dir: Path) -> Dict[str, Path]:
    """Scan `unity/Assets` for FBX models and export normalized `.obj` files per `objectType`."""
    if not assets_dir.exists():
        return {}

    fbx_by_name: Dict[str, Path] = {}
    for p in assets_dir.rglob("*.fbx"):
        if "Scenes" in p.parts:
            continue
        fbx_by_name.setdefault(p.name.lower(), p)

    cache_dir.mkdir(parents=True, exist_ok=True)
    mesh_map: Dict[str, Path] = {}
    for otype, hints in _OBJECT_FBX_HINTS.items():
        out_obj = cache_dir / f"{otype}.obj"
        if out_obj.exists() and out_obj.stat().st_size > 0:
            mesh_map[otype] = out_obj
            continue
        gidx = _OBJECT_FBX_GEOM_INDEX.get(otype, 0)
        for hint in hints:
            src = fbx_by_name.get(hint.lower())
            if src is not None:
                is_group = "_grp" in src.name.lower() or src.name.lower() in ("remotes.fbx", "televisions.fbx")
                if export_fbx_to_unit_obj(src, out_obj, geom_index=gidx, merge_all=not is_group):
                    mesh_map[otype] = out_obj
                    break
    return mesh_map


_MAT_COLOR_FALLBACKS: Dict[str, str] = {
    "cabinetmat": "0.90 0.90 0.88 1",
    "drawermat": "0.86 0.86 0.84 1",
    "floormat": "0.76 0.62 0.44 1",
    "countertopmat": "0.82 0.80 0.76 1",
    "countermat": "0.82 0.80 0.76 1",
    "doormat": "0.35 0.22 0.14 1",
    "baseboardmat": "0.92 0.92 0.90 1",
    "islandmat": "0.32 0.22 0.15 1",
    "sinkmat": "0.75 0.78 0.80 1",
    "stovedarkmat": "0.22 0.22 0.25 1",
    "stovegridmat": "0.18 0.18 0.20 1",
    "stoveglassmat": "0.12 0.14 0.16 1",
    "metalmat": "0.72 0.74 0.78 1",
    "darkbevelmat": "0.18 0.18 0.20 1",
    "wallmat": "0.78 0.64 0.30 1",
    "walltilemat": "0.94 0.94 0.94 1",
    "tilemat": "0.94 0.94 0.94 1",
    "windowmat": "0.75 0.88 0.95 0.35",
    "windowglassmat": "0.75 0.88 0.95 0.35",
    "glassmat": "0.75 0.88 0.95 0.35",
    "illuminatedlightmat": "0.98 0.95 0.80 1",
}


def _fbx_euler_xyz_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(np.radians(rx)), np.sin(np.radians(rx))
    cy, sy = np.cos(np.radians(ry)), np.sin(np.radians(ry))
    cz, sz = np.cos(np.radians(rz)), np.sin(np.radians(rz))
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mz @ my @ mx


def export_fbx_scene_by_material(
    fbx_path: Path,
    out_dir: Path,
    prefix: str,
) -> List[Tuple[str, Path, str]]:
    """Export a full FBX scene (e.g. FloorPlan1_physics.fbx) grouped by Material into Z-up OBJ meshes.

    Returns list of (material_name, obj_path, rgba_str). Skips CeilingMat so top-down views are unobstructed.
    """
    data = fbx_path.read_bytes()
    if not data.startswith(b"Kaydara FBX Binary"):
        return []
    ver = struct.unpack_from("<I", data, 23)[0]
    hdr_fmt = "<QQQB" if ver >= 7500 else "<IIIB"
    hdr_sz = struct.calcsize(hdr_fmt)
    null_sz = 25 if ver >= 7500 else 13

    def read_prop(pos: int) -> Tuple[object, int]:
        t = chr(data[pos])
        pos += 1
        if t == "Y":
            return struct.unpack_from("<h", data, pos)[0], pos + 2
        if t == "C":
            return data[pos] != 0, pos + 1
        if t == "I":
            return struct.unpack_from("<i", data, pos)[0], pos + 4
        if t == "F":
            return struct.unpack_from("<f", data, pos)[0], pos + 4
        if t == "D":
            return struct.unpack_from("<d", data, pos)[0], pos + 8
        if t == "L":
            return struct.unpack_from("<q", data, pos)[0], pos + 8
        if t in ("S", "R"):
            n = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            return data[pos : pos + n], pos + n
        if t in ("d", "f", "i", "l", "b"):
            alen, enc, clen = struct.unpack_from("<III", data, pos)
            pos += 12
            raw = data[pos : pos + clen]
            pos += clen
            if enc == 1:
                raw = zlib.decompress(raw)
            fmt_ch = {"d": "d", "f": "f", "i": "i", "l": "q", "b": "B"}[t]
            return struct.unpack_from(f"<{alen}{fmt_ch}", raw), pos
        raise ValueError(f"Unsupported FBX property type: {t}")

    geoms: Dict[int, Tuple[np.ndarray, List[Tuple[int, int, int]], Optional[Tuple[int, ...]]]] = {}
    models: Dict[int, Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
    materials: Dict[int, Tuple[str, str]] = {}
    geom_to_model: Dict[int, int] = {}
    model_parent: Dict[int, int] = {}
    model_mats: Dict[int, List[int]] = {}

    def walk_objects(pos: int, end_limit: int) -> None:
        while pos + null_sz <= end_limit:
            end_off, nprops, _, nlen = struct.unpack_from(hdr_fmt, data, pos)
            if end_off == 0:
                break
            cname = data[pos + hdr_sz : pos + hdr_sz + nlen].decode("utf-8", "ignore")
            ppos = pos + hdr_sz + nlen
            props = []
            for _ in range(nprops):
                v, ppos = read_prop(ppos)
                props.append(v)

            if cname == "Geometry" and props:
                gid = int(props[0])
                verts_raw = idx_raw = mat_idx_raw = None
                cpos = ppos
                while cpos + null_sz <= end_off:
                    ce, cn, _, cnl = struct.unpack_from(hdr_fmt, data, cpos)
                    if ce == 0:
                        break
                    sub = data[cpos + hdr_sz : cpos + hdr_sz + cnl].decode("utf-8", "ignore")
                    cppos = cpos + hdr_sz + cnl
                    cprops = []
                    for _ in range(cn):
                        cv, cppos = read_prop(cppos)
                        cprops.append(cv)
                    if sub == "Vertices" and cprops:
                        verts_raw = cprops[0]
                    elif sub == "PolygonVertexIndex" and cprops:
                        idx_raw = cprops[0]
                    elif sub == "LayerElementMaterial":
                        # Look for Materials array inside LayerElementMaterial
                        mpos = cppos
                        while mpos + null_sz <= ce:
                            me, mn, _, mnl = struct.unpack_from(hdr_fmt, data, mpos)
                            if me == 0:
                                break
                            mname = data[mpos + hdr_sz : mpos + hdr_sz + mnl].decode("utf-8", "ignore")
                            mppos = mpos + hdr_sz + mnl
                            if mname == "Materials" and mn > 0:
                                mv, _ = read_prop(mppos)
                                mat_idx_raw = mv
                            mpos = me
                    cpos = ce
                if verts_raw is not None and idx_raw is not None and len(verts_raw) >= 9:
                    verts = np.asarray(verts_raw, dtype=np.float64).reshape(-1, 3)
                    tris: List[Tuple[int, int, int]] = []
                    tri_mats: List[int] = []
                    poly: List[int] = []
                    poly_i = 0
                    for raw_i in idx_raw:
                        if raw_i < 0:
                            poly.append(-raw_i - 1)
                            m_slot = int(mat_idx_raw[poly_i]) if mat_idx_raw is not None and poly_i < len(mat_idx_raw) else 0
                            if len(poly) >= 3:
                                for k in range(1, len(poly) - 1):
                                    tris.append((poly[0], poly[k], poly[k + 1]))
                                    tri_mats.append(m_slot)
                            poly = []
                            poly_i += 1
                        else:
                            poly.append(int(raw_i))
                    if tris:
                        geoms[gid] = (verts, tris, tuple(tri_mats))

            elif cname == "Model" and len(props) >= 2:
                mid = int(props[0])
                mname = props[1].decode("utf-8", "ignore").split("\x00")[0]
                t = np.zeros(3, dtype=np.float64)
                r = np.zeros(3, dtype=np.float64)
                s = np.ones(3, dtype=np.float64)
                cpos = ppos
                while cpos + null_sz <= end_off:
                    ce, cn, _, cnl = struct.unpack_from(hdr_fmt, data, cpos)
                    if ce == 0:
                        break
                    sub = data[cpos + hdr_sz : cpos + hdr_sz + cnl].decode("utf-8", "ignore")
                    cppos = cpos + hdr_sz + cnl
                    if sub == "Properties70":
                        p70 = cppos
                        while p70 + null_sz <= ce:
                            pe, pn, _, pnl = struct.unpack_from(hdr_fmt, data, p70)
                            if pe == 0:
                                break
                            pppos = p70 + hdr_sz + pnl
                            pvals = []
                            for _ in range(pn):
                                pv, pppos = read_prop(pppos)
                                pvals.append(pv)
                            if len(pvals) >= 7 and isinstance(pvals[0], bytes):
                                pname = pvals[0].decode("utf-8", "ignore")
                                if pname == "Lcl Translation":
                                    t = np.array([float(pvals[4]), float(pvals[5]), float(pvals[6])], dtype=np.float64)
                                elif pname == "Lcl Rotation":
                                    r = np.array([float(pvals[4]), float(pvals[5]), float(pvals[6])], dtype=np.float64)
                                elif pname == "Lcl Scaling":
                                    s = np.array([float(pvals[4]), float(pvals[5]), float(pvals[6])], dtype=np.float64)
                            p70 = pe
                    cpos = ce
                models[mid] = (mname, t, r, s)

            elif cname == "Material" and len(props) >= 2:
                mat_id = int(props[0])
                mat_name = props[1].decode("utf-8", "ignore").split("\x00")[0]
                rgba = _MAT_COLOR_FALLBACKS.get(mat_name.lower(), "0.80 0.78 0.74 1")
                cpos = ppos
                while cpos + null_sz <= end_off:
                    ce, cn, _, cnl = struct.unpack_from(hdr_fmt, data, cpos)
                    if ce == 0:
                        break
                    sub = data[cpos + hdr_sz : cpos + hdr_sz + cnl].decode("utf-8", "ignore")
                    cppos = cpos + hdr_sz + cnl
                    if sub == "Properties70" and mat_name.lower() not in _MAT_COLOR_FALLBACKS:
                        p70 = cppos
                        while p70 + null_sz <= ce:
                            pe, pn, _, pnl = struct.unpack_from(hdr_fmt, data, p70)
                            if pe == 0:
                                break
                            pppos = p70 + hdr_sz + pnl
                            pvals = []
                            for _ in range(pn):
                                pv, pppos = read_prop(pppos)
                                pvals.append(pv)
                            if len(pvals) >= 7 and isinstance(pvals[0], bytes) and pvals[0].decode("utf-8", "ignore") == "DiffuseColor":
                                rgba = f"{float(pvals[4]):.2f} {float(pvals[5]):.2f} {float(pvals[6]):.2f} 1"
                            p70 = pe
                    cpos = ce
                materials[mat_id] = (mat_name, rgba)

            pos = end_off

    pos = 27
    while pos + null_sz <= len(data):
        end_off, nprops, _, nlen = struct.unpack_from(hdr_fmt, data, pos)
        if end_off == 0:
            break
        name = data[pos + hdr_sz : pos + hdr_sz + nlen].decode("utf-8", "ignore")
        ppos = pos + hdr_sz + nlen
        for _ in range(nprops):
            _, ppos = read_prop(ppos)
        if name == "Objects":
            walk_objects(ppos, end_off)
        elif name == "Connections":
            cpos = ppos
            while cpos + null_sz <= end_off:
                ce, cn, _, cnl = struct.unpack_from(hdr_fmt, data, cpos)
                if ce == 0:
                    break
                cppos = cpos + hdr_sz + cnl
                cprops = []
                for _ in range(cn):
                    cv, cppos = read_prop(cppos)
                    cprops.append(cv)
                if len(cprops) >= 3:
                    src, dst = int(cprops[1]), int(cprops[2])
                    if src in geoms and dst in models:
                        geom_to_model[src] = dst
                    elif src in models and dst in models:
                        model_parent[src] = dst
                    elif src in materials and dst in models:
                        model_mats.setdefault(dst, []).append(src)
                cpos = ce
        pos = end_off

    def get_model_mat4(mid: int, visiting: Optional[set[int]] = None) -> np.ndarray:
        if mid == 0 or mid not in models:
            return np.eye(4, dtype=np.float64)
        visiting = visiting or set()
        if mid in visiting:
            return np.eye(4, dtype=np.float64)
        visiting.add(mid)
        _, t, r, s = models[mid]
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = _fbx_euler_xyz_mat(r[0], r[1], r[2]) * s[np.newaxis, :]
        m[:3, 3] = t
        pm = get_model_mat4(model_parent.get(mid, 0), visiting)
        return pm @ m

    # Auto-detect cm -> m unit scale (FBX scenes in AI2-THOR are in cm, extents ~500)
    all_max = max((float(np.abs(v).max()) for v, _, _ in geoms.values()), default=1.0)
    unit_scale = 0.01 if all_max > 20.0 else 1.0

    # Group world-space Z-up triangles by material name
    grouped_verts: Dict[str, List[np.ndarray]] = {}
    grouped_tris: Dict[str, List[Tuple[int, int, int]]] = {}
    grouped_voffs: Dict[str, int] = {}
    mat_rgba: Dict[str, str] = {}

    for gid, (verts, tris, tri_mats) in geoms.items():
        mid = geom_to_model.get(gid, 0)
        wmat = get_model_mat4(mid)
        v_h = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float64)])
        v_world = (v_h @ wmat.T)[:, :3] * unit_scale
        # Unity imports right-handed FBX by negating X: (x, y, z)_fbx -> (-x, y, z)_unity.
        # Converting Unity Y-up to MuJoCo Z-up gives (-x, z, y), which has det = +1 (preserves handedness).
        v_mj = np.column_stack((-v_world[:, 0], v_world[:, 2], v_world[:, 1]))

        m_list = model_mats.get(mid, [])
        # Partition triangles by material slot
        by_slot: Dict[int, List[Tuple[int, int, int]]] = {}
        for tri, slot in zip(tris, tri_mats):
            by_slot.setdefault(slot, []).append(tri)

        # Since (-x, z, y) has det = +1, only reverse winding when wmat itself has negative det.
        flip_winding = float(np.linalg.det(wmat[:3, :3])) < 0.0
        for slot, slot_tris in by_slot.items():
            mat_id = m_list[slot] if slot < len(m_list) else (m_list[0] if m_list else -1)
            mat_name, rgba = materials.get(mat_id, ("DefaultArchMat", "0.82 0.80 0.76 1"))
            low_m = mat_name.lower()
            if "ceiling" in low_m or "floormat" in low_m or low_m in ("ps_mat", "default"):
                continue
            mat_rgba[mat_name] = rgba
            voff = grouped_voffs.get(mat_name, 0)
            grouped_verts.setdefault(mat_name, []).append(v_mj)
            if flip_winding:
                grouped_tris.setdefault(mat_name, []).extend((a + voff, c + voff, b + voff) for a, b, c in slot_tris)
            else:
                grouped_tris.setdefault(mat_name, []).extend((a + voff, b + voff, c + voff) for a, b, c in slot_tris)
            grouped_voffs[mat_name] = voff + len(v_mj)

    out_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Tuple[str, Path, str]] = []
    for mat_name, v_chunks in grouped_verts.items():
        all_v = np.vstack(v_chunks)
        all_t = grouped_tris[mat_name]
        safe = "".join(c if c.isalnum() or c == "_" else "_" for c in mat_name)
        obj_path = out_dir / f"{prefix}_{safe}.obj"
        lines = [f"# {fbx_path.name} ({mat_name})\n"]
        for v in all_v:
            lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for a, b, c in all_t:
            lines.append(f"f {a + 1} {b + 1} {c + 1}\n")
        obj_path.write_text("".join(lines), encoding="utf-8")
        exported.append((mat_name, obj_path, mat_rgba[mat_name]))
    return exported


_MATERIAL_TEXTURE_HINTS: Dict[str, Tuple[str, ...]] = {
    "floormat": ("TexturesCom_WoodFine0038_1_seamless_albedo_S.png", "TexturesCom_WoodFine0031_1_seamless_albedo_S.png", "CrossHatchWood.jpg"),
    "islandmat": ("DarkWoodPlanks.jpg", "DarkWoodFloors.jpg"),
    "doormat": ("DarkWoodPlanks.jpg", "DarkWoodFloors.jpg"),
    "cabinetmat": ("TexturesCom_WoodWhite1.png", "TexturesCom_WoodWhite.png"),
    "drawermat": ("TexturesCom_WoodWhite1.png", "TexturesCom_WoodWhite.png"),
    "walltilemat": ("WhiteMarbleTiles.jpg", "KitchenTiles3.jpg"),
    "countertopmat": ("TexturesCom_MarbleNoisy0062_1_seamless_S.png", "marbleBase1.png"),
    "countermat": ("TexturesCom_MarbleNoisy0062_1_seamless_S.png", "marbleBase1.png"),
    "sinkmat": ("SteelMetallic2.png", "BrushedIron_AlbedoTransparency.png"),
    "metalmat": ("SteelMetallic2.png", "BrushedIron_AlbedoTransparency.png"),
}


def build_texture_cache(assets_dir: Path, cache_dir: Path) -> Dict[str, Path]:
    """Locate AI2-THOR source textures and convert/cache them as PNG files for MuJoCo."""
    if not assets_dir.exists():
        return {}
    from PIL import Image

    tex_dir = assets_dir / "QuickMaterials" / "SourceTextures"
    if not tex_dir.exists():
        return {}

    by_name = {p.name.lower(): p for p in tex_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    cache_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Path] = {}

    for mat_key, hints in _MATERIAL_TEXTURE_HINTS.items():
        out_png = cache_dir / f"{mat_key}.png"
        if out_png.exists() and out_png.stat().st_size > 0:
            result[mat_key] = out_png
            continue
        for hint in hints:
            src = by_name.get(hint.lower())
            if src is not None:
                try:
                    img = Image.open(src).convert("RGB")
                    # Resize large textures to 512x512 for fast MuJoCo loading
                    if max(img.size) > 512:
                        img.thumbnail((512, 512))
                    img.save(out_png)
                    result[mat_key] = out_png
                    break
                except OSError:
                    continue

    # Extract top-left book cover ("The Path Ahead" white/grey hardcover) from the 6x6 Book atlas
    book_out = cache_dir / "book.png"
    if book_out.exists() and book_out.stat().st_size > 0:
        result["book"] = book_out
    else:
        book_atlas = assets_dir / "Physics" / "SimObjsPhysics" / "Bedroom Objects" / "Book" / "Materials" / "Book_Cover_AlbedoTransparency.png"
        if book_atlas.exists():
            try:
                img = Image.open(book_atlas).convert("RGB")
                w, h = img.size
                # Crop top-left cover (skip narrow spine strip on left ~12%)
                tile_w, tile_h = w // 6, h // 6
                cover = img.crop((int(tile_w * 0.12), 0, tile_w, tile_h))
                cover.save(book_out)
                result["book"] = book_out
            except OSError:
                pass

    # Auto-discover per-object Albedo textures next to each FBX model (for UV-mapped objects like Lettuce, Bread, Tomato, Apple, Potato)
    fbx_by_name: Dict[str, Path] = {}
    for p in assets_dir.rglob("*.fbx"):
        if "Scenes" not in p.parts:
            fbx_by_name.setdefault(p.name.lower(), p)

    _bad_tex_kw = ("normal", "nrm", "metal", "smooth", "rough", "ao", "height", "bump", "mask", "decal", "tablecloth")
    for otype, hints in _OBJECT_FBX_HINTS.items():
        if otype in ("Book", "HousePlant", "Desk", "CoffeeTable", "SaltShaker", "PepperShaker"):
            continue
        obj_key = f"obj_{otype.lower()}"
        out_png = cache_dir / f"{obj_key}.png"
        if out_png.exists() and out_png.stat().st_size > 0:
            result[obj_key] = out_png
            continue
        src = next((fbx_by_name[h.lower()] for h in hints if h.lower() in fbx_by_name), None)
        if src is None:
            continue
        for sdir in (src.parent, src.parent.parent / "Materials"):
            if not sdir.exists():
                continue
            albedos = sorted(
                p
                for p in sdir.iterdir()
                if p.is_file()
                and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                and any(k in p.name.lower() for k in ("albedo", "diffuse"))
                and not any(b in p.name.lower() for b in _bad_tex_kw)
            )
            if albedos:
                try:
                    img = Image.open(albedos[0]).convert("RGB")
                    if max(img.size) > 512:
                        img.thumbnail((512, 512))
                    img.save(out_png)
                    result[obj_key] = out_png
                    break
                except OSError:
                    continue
    return result
