"""All 120 iTHOR-style FloorPlans (Kitchen, Living Room, Bedroom, Bathroom) in MuJoCo MJCF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from mujoco_ai2thor.assets import ASSET_CATALOG, AssetTemplate, build_asset_geoms


@dataclass
class ObjectSpec:
    """Semantic and physical specification for an object in a MuJoCo scene."""

    object_id: str
    object_type: str
    name: str
    body_name: str
    geom_names: List[str]
    pickupable: bool = False
    openable: bool = False
    toggleable: bool = False
    receptacle: bool = False
    sliceable: bool = False
    cookable: bool = False
    breakable: bool = False
    dirtyable: bool = False
    can_fill_with_liquid: bool = False
    moveable: bool = False
    salient_materials: Tuple[str, ...] = ("Plastic",)
    mass: float = 0.5
    joint_name: Optional[str] = None
    open_range: Tuple[float, float] = (0.0, 1.57)
    light_name: Optional[str] = None
    surface_z: Optional[float] = None
    initial_toggled: bool = False


@dataclass
class SceneSpec:
    """Complete scene description + compiled MJCF XML."""

    scene_name: str
    room_bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax) in MuJoCo XY
    agent_start_pos: Tuple[float, float, float]  # MuJoCo (x, y, z_floor)
    agent_start_yaw: float  # AI2-THOR yaw degrees
    agent_start_horizon: float  # AI2-THOR horizon degrees
    objects: Dict[str, ObjectSpec] = field(default_factory=dict)
    xml: str = ""


_FLOORPLAN_RE = re.compile(r"^FloorPlan(\d+)$")


def _format_object_id(object_type: str, pos_mj: Tuple[float, float, float]) -> str:
    """Format AI2-THOR-style ObjectId using Y-up coordinates."""
    x, y_mj, z_mj = pos_mj
    return f"{object_type}|{x:+06.2f}|{z_mj:+06.2f}|{y_mj:+06.2f}"


def _register_asset(
    worldbody: ET.Element,
    objects: Dict[str, ObjectSpec],
    object_type: str,
    idx: int,
    pos_mj: Tuple[float, float, float],
    *,
    freejoint: bool = False,
    object_id_override: Optional[str] = None,
    surface_z: Optional[float] = None,
    light_name: Optional[str] = None,
) -> ObjectSpec:
    tmpl: AssetTemplate = ASSET_CATALOG[object_type]
    body_name = f"{object_type.lower()}_{idx}"
    _, geom_names = build_asset_geoms(worldbody, tmpl, body_name=body_name, pos=pos_mj, freejoint=freejoint)
    obj_id = object_id_override or _format_object_id(object_type, pos_mj)
    spec = ObjectSpec(
        object_id=obj_id,
        object_type=tmpl.object_type,
        name=f"{tmpl.object_type}_{idx}",
        body_name=body_name,
        geom_names=geom_names,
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
        surface_z=surface_z,
        light_name=light_name,
    )
    objects[obj_id] = spec
    return spec


_ROBOT_ACCENTS = (
    "0.20 0.50 0.85 1",  # Robot 0: Blue
    "0.88 0.38 0.15 1",  # Robot 1: Orange
    "0.20 0.72 0.35 1",  # Robot 2: Green
    "0.68 0.28 0.78 1",  # Robot 3: Purple
)


def _add_mobile_manipulator(
    worldbody: ET.Element,
    actuator: ET.Element,
    start_pos: Tuple[float, float, float],
    robot_idx: int = 0,
) -> None:
    """Add an articulated mobile manipulator robot (base + lift + 2-DOF arm + gripper)."""
    sx, sy, _ = start_pos
    prefix = "" if robot_idx == 0 else f"r{robot_idx}_"
    base_name = "robot_base" if robot_idx == 0 else f"robot_base_{robot_idx}"
    ee_name = "robot_ee_site" if robot_idx == 0 else f"robot_ee_site_{robot_idx}"
    accent = _ROBOT_ACCENTS[robot_idx % len(_ROBOT_ACCENTS)]

    robot = ET.SubElement(worldbody, "body", name=base_name, mocap="true", pos=f"{sx:.3f} {sy:.3f} 0.0")
    # Mobile base chassis + wheels
    ET.SubElement(robot, "geom", name=f"{prefix}robot_chassis", group="1", type="cylinder", pos="0 0 0.12", size="0.18 0.10", rgba="0.22 0.24 0.28 1")
    ET.SubElement(robot, "geom", name=f"{prefix}robot_wheel_l", group="1", type="cylinder", pos="-0.17 0 0.06", euler="0 1.5708 0", size="0.06 0.02", rgba="0.10 0.10 0.12 1")
    ET.SubElement(robot, "geom", name=f"{prefix}robot_wheel_r", group="1", type="cylinder", pos="0.17 0 0.06", euler="0 1.5708 0", size="0.06 0.02", rgba="0.10 0.10 0.12 1")
    # Mast & head
    ET.SubElement(robot, "geom", name=f"{prefix}robot_mast", group="1", type="cylinder", pos="0 -0.05 0.55", size="0.035 0.42", rgba="0.72 0.74 0.78 1")
    ET.SubElement(robot, "geom", name=f"{prefix}robot_head", group="1", type="box", pos="0 0.02 0.96", size="0.07 0.06 0.04", rgba=accent)

    # Lift carriage (slide Z)
    lift_j = "arm_lift_joint" if robot_idx == 0 else f"{prefix}arm_lift_joint"
    shoulder_j = "arm_shoulder_joint" if robot_idx == 0 else f"{prefix}arm_shoulder_joint"
    elbow_j = "arm_elbow_joint" if robot_idx == 0 else f"{prefix}arm_elbow_joint"
    gl_j = "gripper_l_joint" if robot_idx == 0 else f"{prefix}gripper_l_joint"
    gr_j = "gripper_r_joint" if robot_idx == 0 else f"{prefix}gripper_r_joint"

    lift = ET.SubElement(robot, "body", name=f"{prefix}robot_lift", pos="0 0.03 0.55")
    ET.SubElement(lift, "joint", name=lift_j, type="slide", axis="0 0 1", range="-0.25 0.35", damping="8.0")
    ET.SubElement(lift, "geom", name=f"{prefix}robot_lift_geom", group="1", type="box", size="0.05 0.05 0.04", rgba=accent, mass="1.0")

    # Shoulder (hinge Z) + Upper arm
    shoulder = ET.SubElement(lift, "body", name=f"{prefix}robot_shoulder", pos="0 0.06 0")
    ET.SubElement(shoulder, "joint", name=shoulder_j, type="hinge", axis="0 0 1", range="-1.57 1.57", damping="3.0")
    ET.SubElement(shoulder, "geom", name=f"{prefix}robot_upper_arm", group="1", type="box", pos="0 0.14 0", size="0.025 0.14 0.025", rgba="0.80 0.82 0.85 1", mass="0.6")

    # Elbow (hinge Z) + Forearm + Gripper
    elbow = ET.SubElement(shoulder, "body", name=f"{prefix}robot_elbow", pos="0 0.28 0")
    ET.SubElement(elbow, "joint", name=elbow_j, type="hinge", axis="0 0 1", range="-1.57 1.57", damping="2.0")
    ET.SubElement(elbow, "geom", name=f"{prefix}robot_forearm", group="1", type="box", pos="0 0.12 0", size="0.02 0.12 0.02", rgba=accent, mass="0.4")
    ET.SubElement(elbow, "site", name=ee_name, pos="0 0.27 0", size="0.02")

    # Parallel gripper fingers
    gl = ET.SubElement(elbow, "body", name=f"{prefix}robot_gripper_l", pos="-0.03 0.25 0")
    ET.SubElement(gl, "joint", name=gl_j, type="slide", axis="1 0 0", range="-0.03 0.03", damping="2.0")
    ET.SubElement(gl, "geom", name=f"{prefix}robot_gripper_l_geom", group="1", type="box", size="0.008 0.035 0.015", rgba="0.15 0.15 0.18 1", mass="0.1")

    gr = ET.SubElement(elbow, "body", name=f"{prefix}robot_gripper_r", pos="0.03 0.25 0")
    ET.SubElement(gr, "joint", name=gr_j, type="slide", axis="1 0 0", range="-0.03 0.03", damping="2.0")
    ET.SubElement(gr, "geom", name=f"{prefix}robot_gripper_r_geom", group="1", type="box", size="0.008 0.035 0.015", rgba="0.15 0.15 0.18 1", mass="0.1")

    # Position actuators for smooth joint control
    ET.SubElement(actuator, "position", name=f"{prefix}act_lift", joint=lift_j, kp="120")
    ET.SubElement(actuator, "position", name=f"{prefix}act_shoulder", joint=shoulder_j, kp="60")
    ET.SubElement(actuator, "position", name=f"{prefix}act_elbow", joint=elbow_j, kp="40")
    ET.SubElement(actuator, "position", name=f"{prefix}act_gripper_l", joint=gl_j, kp="30")
    ET.SubElement(actuator, "position", name=f"{prefix}act_gripper_r", joint=gr_j, kp="30")


def _base_mjcf(
    scene_name: str,
    half_x: float,
    half_y: float,
    wall_h: float = 2.8,
    fov: float = 90.0,
    floor_rgb1: str = "0.82 0.78 0.72",
    floor_rgb2: str = "0.72 0.67 0.60",
    wall_rgb: str = "0.92 0.91 0.88",
    agent_count: int = 1,
) -> Tuple[ET.Element, ET.Element]:
    mujoco_el = ET.Element("mujoco", model=scene_name)
    ET.SubElement(mujoco_el, "compiler", angle="radian", coordinate="local")
    ET.SubElement(mujoco_el, "option", gravity="0 0 -9.81", timestep="0.005", integrator="implicitfast")

    visual = ET.SubElement(mujoco_el, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.45 0.45 0.45", ambient="0.35 0.35 0.35", specular="0.1 0.1 0.1")
    ET.SubElement(visual, "global", offwidth="1920", offheight="1080")

    asset = ET.SubElement(mujoco_el, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="floor_tex",
        type="2d",
        builtin="checker",
        rgb1=floor_rgb1,
        rgb2=floor_rgb2,
        width="512",
        height="512",
    )
    ET.SubElement(asset, "material", name="floor_mat", texture="floor_tex", texrepeat="6 6", reflectance="0.1")
    ET.SubElement(asset, "texture", name="wall_tex", type="2d", builtin="flat", rgb1=wall_rgb, width="128", height="128")
    ET.SubElement(asset, "material", name="wall_mat", texture="wall_tex", specular="0.05")

    worldbody = ET.SubElement(mujoco_el, "worldbody")
    ET.SubElement(worldbody, "light", name="ceiling_light", pos="0 0 2.6", dir="0 0 -1", diffuse="0.8 0.8 0.78", directional="false")

    cam_body = ET.SubElement(worldbody, "body", name="agent_cam_body", mocap="true", pos="0 0 0.9")
    ET.SubElement(cam_body, "camera", name="agent_camera", pos="0 0 0", quat="1 0 0 0", fovy=str(fov))

    tp_body = ET.SubElement(worldbody, "body", name="third_party_cam_body", mocap="true", pos="1.8 -1.8 1.6")
    ET.SubElement(tp_body, "camera", name="third_party_camera", pos="0 0 0", quat="1 0 0 0", fovy="65")

    actuator = ET.SubElement(mujoco_el, "actuator")
    for r_idx in range(max(1, agent_count)):
        _add_mobile_manipulator(worldbody, actuator, (0.0, -1.0, 0.0), robot_idx=r_idx)

    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        size=f"{half_x + 1.0:.2f} {half_y + 1.0:.2f} 0.1",
        material="floor_mat",
        friction="1.0 0.01 0.001",
    )

    t = 0.1
    zh = wall_h / 2.0
    ET.SubElement(worldbody, "geom", name="wall_north", type="box", pos=f"0 {half_y + t:.2f} {zh:.2f}", size=f"{half_x + t*2:.2f} {t} {zh:.2f}", material="wall_mat")
    ET.SubElement(worldbody, "geom", name="wall_south", type="box", pos=f"0 {-half_y - t:.2f} {zh:.2f}", size=f"{half_x + t*2:.2f} {t} {zh:.2f}", material="wall_mat")
    ET.SubElement(worldbody, "geom", name="wall_east", type="box", pos=f"{half_x + t:.2f} 0 {zh:.2f}", size=f"{t} {half_y:.2f} {zh:.2f}", material="wall_mat")
    ET.SubElement(worldbody, "geom", name="wall_west", type="box", pos=f"{-half_x - t:.2f} 0 {zh:.2f}", size=f"{t} {half_y:.2f} {zh:.2f}", material="wall_mat")

    return mujoco_el, worldbody


def _add_fridge(worldbody: ET.Element, objects: Dict[str, ObjectSpec], idx: int, pos_xy: Tuple[float, float], override_id: Optional[str] = None) -> None:
    fx, fy = pos_xy
    fridge_body = ET.SubElement(worldbody, "body", name=f"fridge_{idx}", pos=f"{fx:.2f} {fy:.2f} 0.9")
    ET.SubElement(fridge_body, "geom", name=f"fridge_{idx}_body_geom", type="box", size="0.4 0.4 0.9", rgba="0.88 0.90 0.92 1")
    door_body = ET.SubElement(fridge_body, "body", name=f"fridge_{idx}_door", pos="-0.4 -0.41 0")
    jname = f"fridge_{idx}_door_joint"
    gname = f"fridge_{idx}_door_geom"
    ET.SubElement(door_body, "joint", name=jname, type="hinge", axis="0 0 1", pos="0 0 0", range="-1.8 0", damping="2.0")
    ET.SubElement(door_body, "geom", name=gname, type="box", pos="0.4 0 0", size="0.39 0.03 0.88", rgba="0.80 0.84 0.88 1", mass="2.0")
    oid = override_id or _format_object_id("Fridge", (fx, fy, 0.9))
    objects[oid] = ObjectSpec(
        object_id=oid,
        object_type="Fridge",
        name=f"Fridge_{idx}",
        body_name=f"fridge_{idx}_door",
        geom_names=[gname],
        openable=True,
        receptacle=True,
        salient_materials=("Metal",),
        joint_name=jname,
        open_range=(0.0, -1.6),
    )


def _add_drawer(worldbody: ET.Element, objects: Dict[str, ObjectSpec], idx: int, pos_mj: Tuple[float, float, float], override_id: Optional[str] = None) -> None:
    dx, dy, dz = pos_mj
    bname = f"drawer_{idx}"
    jname = f"drawer_{idx}_joint"
    gname = f"drawer_{idx}_geom"
    drawer_body = ET.SubElement(worldbody, "body", name=bname, pos=f"{dx:.2f} {dy:.2f} {dz:.2f}")
    ET.SubElement(drawer_body, "joint", name=jname, type="slide", axis="0 -1 0", range="0 0.35", damping="5.0")
    ET.SubElement(drawer_body, "geom", name=gname, type="box", size="0.35 0.04 0.10", rgba="0.65 0.45 0.28 1", mass="1.0")
    oid = override_id or _format_object_id("Drawer", pos_mj)
    objects[oid] = ObjectSpec(
        object_id=oid,
        object_type="Drawer",
        name=f"Drawer_{idx}",
        body_name=bname,
        geom_names=[gname],
        openable=True,
        receptacle=True,
        salient_materials=("Wood",),
        joint_name=jname,
        open_range=(0.0, 0.32),
    )


def _add_cabinet(worldbody: ET.Element, objects: Dict[str, ObjectSpec], idx: int, pos_mj: Tuple[float, float, float], override_id: Optional[str] = None) -> None:
    cx, cy, cz = pos_mj
    bname = f"cabinet_door_{idx}"
    jname = f"cabinet_{idx}_joint"
    gname = f"cabinet_door_{idx}_geom"
    cab_door = ET.SubElement(worldbody, "body", name=bname, pos=f"{cx:.2f} {cy:.2f} {cz:.2f}")
    ET.SubElement(cab_door, "joint", name=jname, type="hinge", axis="0 0 1", range="-1.6 0", damping="2.0")
    ET.SubElement(cab_door, "geom", name=gname, type="box", pos="0.2 0 0", size="0.2 0.02 0.35", rgba="0.78 0.80 0.82 1", mass="1.0")
    oid = override_id or _format_object_id("Cabinet", pos_mj)
    objects[oid] = ObjectSpec(
        object_id=oid,
        object_type="Cabinet",
        name=f"Cabinet_{idx}",
        body_name=bname,
        geom_names=[gname],
        openable=True,
        receptacle=True,
        salient_materials=("Wood",),
        joint_name=jname,
        open_range=(0.0, -1.5),
    )


def _place_items_on_surface(
    worldbody: ET.Element,
    objects: Dict[str, ObjectSpec],
    rng: random.Random,
    item_types: List[str],
    center_xy: Tuple[float, float],
    span_xy: Tuple[float, float],
    surface_z: float,
    start_idx: int,
) -> int:
    """Place a list of pickupable items across a receptacle's top surface without overlap."""
    cx, cy = center_xy
    sx, sy = span_xy
    n = len(item_types)
    idx = start_idx
    cols = max(1, min(n, 5))
    for i, otype in enumerate(item_types):
        tmpl = ASSET_CATALOG[otype]
        col = i % cols
        row = i // cols
        rows = max(1, (n + cols - 1) // cols)
        ox = cx + ((col + 0.5) / cols - 0.5) * (sx * 1.6) + rng.uniform(-0.02, 0.02)
        oy = cy + ((row + 0.5) / rows - 0.5) * (sy * 1.4) + rng.uniform(-0.02, 0.02)
        oz = surface_z + tmpl.half_size[2] + 0.005
        _register_asset(worldbody, objects, otype, idx, (ox, oy, oz), freejoint=True)
        idx += 1
    return idx


def _add_light_switch(worldbody: ET.Element, objects: Dict[str, ObjectSpec], half_x: float) -> None:
    spec = _register_asset(worldbody, objects, "LightSwitch", 1, (-half_x + 0.02, -0.5, 1.15), light_name="ceiling_light")
    spec.initial_toggled = True


def _build_kitchen(idx: int, agent_count: int = 1) -> SceneSpec:
    """Build Kitchen scenes FloorPlan1..FloorPlan30."""
    scene_name = f"FloorPlan{idx}"
    if idx == 1:
        half_x, half_y = 2.5, 2.5
        mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, agent_count=agent_count)
        objects: Dict[str, ObjectSpec] = {}
        _register_asset(worldbody, objects, "CounterTop", 1, (0.0, 1.95, 0.42), object_id_override="CounterTop|+00.00|+00.84|+01.95", surface_z=0.84)
        _register_asset(worldbody, objects, "DiningTable", 1, (-0.9, 0.2, 0.375), object_id_override="DiningTable|-00.90|+00.75|+00.20", surface_z=0.75)
        _add_fridge(worldbody, objects, 1, (1.85, 1.85), override_id="Fridge|+01.85|+00.90|+01.85")
        _add_drawer(worldbody, objects, 1, (0.0, 1.48, 0.65), override_id="Drawer|+00.00|+00.65|+01.48")
        _add_cabinet(worldbody, objects, 1, (-0.85, 1.50, 1.45))
        _add_light_switch(worldbody, objects, half_x)

        ET.SubElement(worldbody, "light", name="microwave_light", pos="0.8 1.65 1.05", dir="0 -1 0", diffuse="0 0 0", active="false")
        _register_asset(worldbody, objects, "Microwave", 1, (0.8, 1.9, 1.00), object_id_override="Microwave|+00.80|+01.00|+01.90", light_name="microwave_light")
        _register_asset(worldbody, objects, "Toaster", 1, (-0.65, 1.92, 0.93))
        _register_asset(worldbody, objects, "CoffeeMachine", 1, (0.50, 1.95, 1.00))
        _register_asset(worldbody, objects, "Sink", 1, (-1.15, 1.95, 0.84), surface_z=0.88)
        _register_asset(worldbody, objects, "SinkBasin", 1, (-1.15, 1.95, 0.86), surface_z=0.86)
        _register_asset(worldbody, objects, "Faucet", 1, (-1.15, 2.20, 0.96))
        _register_asset(worldbody, objects, "StoveBurner", 1, (0.05, 2.15, 0.855), surface_z=0.87)
        _register_asset(worldbody, objects, "StoveBurner", 2, (0.30, 2.15, 0.855), surface_z=0.87)
        _register_asset(worldbody, objects, "GarbageCan", 1, (1.80, 0.85, 0.20))

        _register_asset(worldbody, objects, "Apple", 1, (-0.7, 0.25, 0.81), freejoint=True, object_id_override="Apple|-00.70|+00.81|+00.25")
        _register_asset(worldbody, objects, "Mug", 1, (-1.05, 0.15, 0.82), freejoint=True, object_id_override="Mug|-01.05|+00.82|+00.15")
        _register_asset(worldbody, objects, "Bowl", 1, (-0.2, 1.85, 0.89), freejoint=True, object_id_override="Bowl|-00.20|+00.89|+01.85")
        _register_asset(worldbody, objects, "Bottle", 1, (0.25, 1.82, 0.95), freejoint=True, object_id_override="Bottle|+00.25|+00.95|+01.82")
        _register_asset(worldbody, objects, "Plate", 1, (-0.85, 0.0, 0.77), freejoint=True, object_id_override="Plate|-00.85|+00.77|+00.00")
        _register_asset(worldbody, objects, "Knife", 1, (-0.55, 0.10, 0.765), freejoint=True)
        _register_asset(worldbody, objects, "Bread", 1, (-1.15, 0.35, 0.80), freejoint=True)
        _register_asset(worldbody, objects, "Tomato", 1, (-0.45, 1.80, 0.89), freejoint=True)
        _register_asset(worldbody, objects, "Lettuce", 1, (-0.55, 0.45, 0.83), freejoint=True)
        _register_asset(worldbody, objects, "Potato", 1, (-0.95, 0.48, 0.80), freejoint=True)
        _register_asset(worldbody, objects, "Egg", 1, (-1.25, 0.05, 0.80), freejoint=True)
        _register_asset(worldbody, objects, "Fork", 1, (-0.65, -0.05, 0.765), freejoint=True)
        _register_asset(worldbody, objects, "Spoon", 1, (-0.75, -0.05, 0.765), freejoint=True)
        _register_asset(worldbody, objects, "ButterKnife", 1, (-1.05, -0.05, 0.765), freejoint=True)
        _register_asset(worldbody, objects, "Pot", 1, (0.05, 2.15, 0.94), freejoint=True)
        _register_asset(worldbody, objects, "Pan", 1, (0.30, 2.15, 0.90), freejoint=True)
        _register_asset(worldbody, objects, "Kettle", 1, (-0.40, 2.10, 0.94), freejoint=True)
        _register_asset(worldbody, objects, "Cup", 1, (-1.20, 0.45, 0.81), freejoint=True)
        _register_asset(worldbody, objects, "DishSponge", 1, (-0.90, 1.80, 0.86), freejoint=True)
        _register_asset(worldbody, objects, "Spatula", 1, (-0.10, 1.65, 0.855), freejoint=True)

        return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.0, -1.0, 0.0), 0.0, 0.0, objects, ET.tostring(mujoco_el, encoding="unicode"))

    rng = random.Random(1000 + idx)
    half_x = round(rng.uniform(2.3, 3.1), 2)
    half_y = round(rng.uniform(2.3, 3.1), 2)
    floor_c1 = f"{rng.uniform(0.75, 0.88):.2f} {rng.uniform(0.72, 0.84):.2f} {rng.uniform(0.66, 0.78):.2f}"
    floor_c2 = f"{rng.uniform(0.62, 0.74):.2f} {rng.uniform(0.60, 0.70):.2f} {rng.uniform(0.55, 0.65):.2f}"
    mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, floor_rgb1=floor_c1, floor_rgb2=floor_c2, agent_count=agent_count)
    objects = {}

    cy = half_y - 0.55
    _register_asset(worldbody, objects, "CounterTop", 1, (0.0, cy, 0.42), surface_z=0.84)
    _add_fridge(worldbody, objects, 1, (half_x - 0.65, half_y - 0.65))
    _add_drawer(worldbody, objects, 1, (0.0, cy - 0.44, 0.65))
    _add_cabinet(worldbody, objects, 1, (-0.85, cy - 0.40, 1.45))
    _add_light_switch(worldbody, objects, half_x)

    tx = rng.choice([-0.9, 0.9, -0.8])
    ty = rng.uniform(-0.2, 0.4)
    _register_asset(worldbody, objects, "DiningTable", 1, (tx, ty, 0.375), surface_z=0.75)

    ET.SubElement(worldbody, "light", name="microwave_light", pos=f"0.6 {cy - 0.25:.2f} 1.05", dir="0 -1 0", diffuse="0 0 0", active="false")
    _register_asset(worldbody, objects, "Microwave", 1, (0.6, cy, 1.00), light_name="microwave_light")
    _register_asset(worldbody, objects, "Toaster", 1, (-0.35, cy + 0.15, 0.93))
    _register_asset(worldbody, objects, "CoffeeMachine", 1, (-0.65, cy, 1.00))
    _register_asset(worldbody, objects, "Sink", 1, (-1.10, cy, 0.84), surface_z=0.88)
    _register_asset(worldbody, objects, "SinkBasin", 1, (-1.10, cy, 0.86), surface_z=0.86)
    _register_asset(worldbody, objects, "Faucet", 1, (-1.10, cy + 0.22, 0.96))
    _register_asset(worldbody, objects, "StoveBurner", 1, (0.10, cy + 0.18, 0.855), surface_z=0.87)
    _register_asset(worldbody, objects, "GarbageCan", 1, (-half_x + 0.45, half_y - 0.45, 0.20))

    counter_items = ["Bowl", "Bottle", "Pot", "Pan", "Kettle", "DishSponge", "Spatula", "SaltShaker", "PepperShaker"]
    table_items = ["Apple", "Tomato", "Lettuce", "Potato", "Bread", "Egg", "Knife", "ButterKnife", "Fork", "Spoon", "Mug", "Cup", "Plate"]
    next_idx = _place_items_on_surface(worldbody, objects, rng, counter_items, (0.0, cy - 0.12), (0.85, 0.18), 0.84, 1)
    _place_items_on_surface(worldbody, objects, rng, table_items, (tx, ty), (0.55, 0.38), 0.75, next_idx)

    return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.0, -half_y + 0.9, 0.0), 0.0, 0.0, objects, ET.tostring(mujoco_el, encoding="unicode"))


def _build_living_room(idx: int, agent_count: int = 1) -> SceneSpec:
    """Build Living Room scenes FloorPlan201..FloorPlan230."""
    scene_name = f"FloorPlan{idx}"
    if idx == 201:
        half_x, half_y = 2.8, 2.8
        mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, agent_count=agent_count)
        objects: Dict[str, ObjectSpec] = {}
        _register_asset(worldbody, objects, "Sofa", 1, (0.0, 1.9, 0.25), object_id_override="Sofa|+00.00|+00.50|+01.90", surface_z=0.50)
        _register_asset(worldbody, objects, "CoffeeTable", 1, (0.0, 0.6, 0.22), object_id_override="CoffeeTable|+00.00|+00.44|+00.60", surface_z=0.44)
        ET.SubElement(worldbody, "light", name="floor_lamp_light", pos="1.6 1.8 1.55", dir="0 0 -1", diffuse="0.9 0.85 0.6", active="false")
        _register_asset(worldbody, objects, "FloorLamp", 1, (1.6, 1.8, 0.75), object_id_override="FloorLamp|+01.60|+00.75|+01.80", light_name="floor_lamp_light")
        _register_asset(worldbody, objects, "ArmChair", 1, (-1.6, 1.4, 0.25), surface_z=0.50)
        _register_asset(worldbody, objects, "TVStand", 1, (0.0, -2.2, 0.25), surface_z=0.50)
        _register_asset(worldbody, objects, "Television", 1, (0.0, -2.2, 0.81))
        _register_asset(worldbody, objects, "SideTable", 1, (-1.45, 1.9, 0.28), surface_z=0.56)
        _register_asset(worldbody, objects, "GarbageCan", 1, (2.0, -2.0, 0.20))
        _register_asset(worldbody, objects, "HousePlant", 1, (-2.0, 2.1, 0.25))
        _add_light_switch(worldbody, objects, half_x)

        _register_asset(worldbody, objects, "Book", 1, (-0.2, 0.6, 0.465), freejoint=True, object_id_override="Book|-00.20|+00.47|+00.60")
        _register_asset(worldbody, objects, "Box", 1, (0.25, 0.55, 0.50), freejoint=True, object_id_override="Box|+00.25|+00.50|+00.55")
        _register_asset(worldbody, objects, "Mug", 1, (0.0, 0.72, 0.50), freejoint=True, object_id_override="Mug|+00.00|+00.50|+00.72")
        _register_asset(worldbody, objects, "RemoteControl", 1, (0.35, 0.70, 0.46), freejoint=True)
        _register_asset(worldbody, objects, "Laptop", 1, (-0.35, 1.85, 0.52), freejoint=True)
        _register_asset(worldbody, objects, "Pillow", 1, (0.45, 1.90, 0.56), freejoint=True)
        _register_asset(worldbody, objects, "Newspaper", 1, (-0.42, 0.52, 0.455), freejoint=True)
        _register_asset(worldbody, objects, "TissueBox", 1, (-1.45, 1.90, 0.615), freejoint=True)
        _register_asset(worldbody, objects, "KeyChain", 1, (0.0, 0.45, 0.455), freejoint=True)
        _register_asset(worldbody, objects, "CreditCard", 1, (-0.15, 0.42, 0.445), freejoint=True)
        _register_asset(worldbody, objects, "Watch", 1, (0.15, 0.42, 0.452), freejoint=True)
        _register_asset(worldbody, objects, "Vase", 1, (0.42, -2.20, 0.62), freejoint=True)
        _register_asset(worldbody, objects, "Candle", 1, (-0.42, -2.20, 0.555), freejoint=True)

        return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.0, -1.2, 0.0), 0.0, 10.0, objects, ET.tostring(mujoco_el, encoding="unicode"))

    rng = random.Random(2000 + idx)
    half_x = round(rng.uniform(2.6, 3.3), 2)
    half_y = round(rng.uniform(2.6, 3.3), 2)
    mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, wall_rgb=f"{rng.uniform(0.86, 0.95):.2f} {rng.uniform(0.85, 0.93):.2f} {rng.uniform(0.82, 0.90):.2f}", agent_count=agent_count)
    objects = {}

    sofa_y = half_y - 0.8
    _register_asset(worldbody, objects, "Sofa", 1, (0.0, sofa_y, 0.25), surface_z=0.50)
    _register_asset(worldbody, objects, "CoffeeTable", 1, (0.0, sofa_y - 1.25, 0.22), surface_z=0.44)
    _register_asset(worldbody, objects, "SideTable", 1, (-1.45, sofa_y, 0.28), surface_z=0.56)
    _register_asset(worldbody, objects, "ArmChair", 1, (rng.choice([-1.7, 1.7]), sofa_y - 0.6, 0.25), surface_z=0.50)
    _register_asset(worldbody, objects, "TVStand", 1, (0.0, -half_y + 0.55, 0.25), surface_z=0.50)
    _register_asset(worldbody, objects, "Television", 1, (0.0, -half_y + 0.55, 0.81))
    ET.SubElement(worldbody, "light", name="floor_lamp_light", pos="1.7 1.7 1.55", dir="0 0 -1", diffuse="0.9 0.85 0.6", active="false")
    _register_asset(worldbody, objects, "FloorLamp", 1, (1.7, 1.7, 0.75), light_name="floor_lamp_light")
    _register_asset(worldbody, objects, "HousePlant", 1, (-half_x + 0.45, half_y - 0.45, 0.25))
    _register_asset(worldbody, objects, "GarbageCan", 1, (half_x - 0.45, -half_y + 0.45, 0.20))
    _add_light_switch(worldbody, objects, half_x)

    table_items = ["Book", "Newspaper", "Box", "RemoteControl", "KeyChain", "CreditCard", "Watch", "Mug", "TissueBox", "Candle"]
    sofa_items = ["Pillow", "Laptop", "CellPhone"]
    next_idx = _place_items_on_surface(worldbody, objects, rng, table_items, (0.0, sofa_y - 1.25), (0.55, 0.30), 0.44, 1)
    _place_items_on_surface(worldbody, objects, rng, sofa_items, (0.0, sofa_y), (0.75, 0.20), 0.50, next_idx)

    return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.0, -half_y + 1.0, 0.0), 0.0, 10.0, objects, ET.tostring(mujoco_el, encoding="unicode"))


def _build_bedroom(idx: int, agent_count: int = 1) -> SceneSpec:
    """Build Bedroom scenes FloorPlan301..FloorPlan330."""
    scene_name = f"FloorPlan{idx}"
    if idx == 301:
        half_x, half_y = 2.4, 2.4
        mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, agent_count=agent_count)
        objects: Dict[str, ObjectSpec] = {}
        _register_asset(worldbody, objects, "Bed", 1, (-1.1, 1.1, 0.25), object_id_override="Bed|-01.10|+00.50|+01.10", surface_z=0.50)
        _register_asset(worldbody, objects, "Desk", 1, (1.2, 1.5, 0.37), object_id_override="Desk|+01.20|+00.74|+01.50", surface_z=0.74)
        ET.SubElement(worldbody, "light", name="desk_lamp_light", pos="1.55 1.65 1.15", dir="0 0 -1", diffuse="0.9 0.85 0.65", active="false")
        _register_asset(worldbody, objects, "DeskLamp", 1, (1.55, 1.65, 0.90), object_id_override="DeskLamp|+01.55|+00.90|+01.65", light_name="desk_lamp_light")
        _register_asset(worldbody, objects, "Chair", 1, (1.2, 0.75, 0.23))
        _register_asset(worldbody, objects, "Dresser", 1, (0.0, 2.05, 0.42), surface_z=0.84)
        _register_asset(worldbody, objects, "Mirror", 1, (0.0, 2.32, 1.35))
        _register_asset(worldbody, objects, "GarbageCan", 1, (1.9, 0.9, 0.20))
        _add_light_switch(worldbody, objects, half_x)

        _register_asset(worldbody, objects, "Book", 1, (1.05, 1.45, 0.765), freejoint=True, object_id_override="Book|+01.05|+00.77|+01.45")
        _register_asset(worldbody, objects, "Pen", 1, (1.32, 1.40, 0.76), freejoint=True, object_id_override="Pen|+01.32|+00.76|+01.40")
        _register_asset(worldbody, objects, "AlarmClock", 1, (0.80, 1.60, 0.795), freejoint=True)
        _register_asset(worldbody, objects, "CellPhone", 1, (1.45, 1.35, 0.75), freejoint=True)
        _register_asset(worldbody, objects, "Pillow", 1, (-1.1, 1.6, 0.56), freejoint=True)
        _register_asset(worldbody, objects, "Laptop", 1, (1.15, 1.60, 0.765), freejoint=True)
        _register_asset(worldbody, objects, "Pencil", 1, (1.40, 1.50, 0.755), freejoint=True)
        _register_asset(worldbody, objects, "KeyChain", 1, (0.75, 1.35, 0.755), freejoint=True)
        _register_asset(worldbody, objects, "CreditCard", 1, (0.90, 1.32, 0.745), freejoint=True)
        _register_asset(worldbody, objects, "Watch", 1, (0.15, 2.05, 0.855), freejoint=True)
        _register_asset(worldbody, objects, "TissueBox", 1, (-0.15, 2.05, 0.895), freejoint=True)
        _register_asset(worldbody, objects, "Mug", 1, (1.60, 1.25, 0.80), freejoint=True)

        return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.2, -0.8, 0.0), 0.0, 0.0, objects, ET.tostring(mujoco_el, encoding="unicode"))

    rng = random.Random(3000 + idx)
    half_x = round(rng.uniform(2.3, 2.9), 2)
    half_y = round(rng.uniform(2.3, 2.9), 2)
    mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, agent_count=agent_count)
    objects = {}

    bed_x = rng.choice([-1.1, 1.1])
    desk_x = -bed_x
    _register_asset(worldbody, objects, "Bed", 1, (bed_x, 1.1, 0.25), surface_z=0.50)
    _register_asset(worldbody, objects, "Desk", 1, (desk_x, 1.45, 0.37), surface_z=0.74)
    _register_asset(worldbody, objects, "Dresser", 1, (0.0, half_y - 0.35, 0.42), surface_z=0.84)
    _register_asset(worldbody, objects, "Mirror", 1, (0.0, half_y - 0.06, 1.35))
    ET.SubElement(worldbody, "light", name="desk_lamp_light", pos=f"{desk_x + 0.35:.2f} 1.60 1.15", dir="0 0 -1", diffuse="0.9 0.85 0.65", active="false")
    _register_asset(worldbody, objects, "DeskLamp", 1, (desk_x + 0.35, 1.60, 0.90), light_name="desk_lamp_light")
    _register_asset(worldbody, objects, "Chair", 1, (desk_x, 0.70, 0.23))
    _register_asset(worldbody, objects, "GarbageCan", 1, (desk_x + 0.6, 0.85, 0.20))
    _add_light_switch(worldbody, objects, half_x)

    desk_items = ["Book", "Laptop", "CellPhone", "AlarmClock", "Pen", "Pencil", "KeyChain", "CreditCard", "Watch", "Mug", "TissueBox"]
    bed_items = ["Pillow", "Cloth"]
    next_idx = _place_items_on_surface(worldbody, objects, rng, desk_items, (desk_x, 1.45), (0.55, 0.30), 0.74, 1)
    _place_items_on_surface(worldbody, objects, rng, bed_items, (bed_x, 1.1), (0.5, 0.6), 0.50, next_idx)

    return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.0, -half_y + 0.9, 0.0), 0.0, 0.0, objects, ET.tostring(mujoco_el, encoding="unicode"))


def _build_bathroom(idx: int, agent_count: int = 1) -> SceneSpec:
    """Build Bathroom scenes FloorPlan401..FloorPlan430."""
    scene_name = f"FloorPlan{idx}"
    if idx == 401:
        half_x, half_y = 2.0, 2.0
        mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, floor_rgb1="0.88 0.90 0.92", floor_rgb2="0.80 0.84 0.88", agent_count=agent_count)
        objects: Dict[str, ObjectSpec] = {}
        _register_asset(worldbody, objects, "CounterTop", 1, (0.0, 1.5, 0.42), object_id_override="CounterTop|+00.00|+00.84|+01.50", surface_z=0.84)
        _add_cabinet(worldbody, objects, 1, (-0.4, 1.09, 0.42), override_id="Cabinet|-00.40|+00.42|+01.09")
        _register_asset(worldbody, objects, "Sink", 1, (0.0, 1.50, 0.84), surface_z=0.88)
        _register_asset(worldbody, objects, "SinkBasin", 1, (0.0, 1.50, 0.86), surface_z=0.86)
        _register_asset(worldbody, objects, "Faucet", 1, (0.0, 1.75, 0.96))
        _register_asset(worldbody, objects, "Mirror", 1, (0.0, 1.92, 1.35))
        _register_asset(worldbody, objects, "Toilet", 1, (-1.2, 1.4, 0.22))
        _register_asset(worldbody, objects, "Bathtub", 1, (1.4, 0.2, 0.25), surface_z=0.50)
        _register_asset(worldbody, objects, "GarbageCan", 1, (1.3, 1.4, 0.20))
        _add_light_switch(worldbody, objects, half_x)

        _register_asset(worldbody, objects, "Bottle", 1, (0.2, 1.45, 0.94), freejoint=True, object_id_override="Bottle|+00.20|+00.94|+01.45")
        _register_asset(worldbody, objects, "Cup", 1, (-0.2, 1.45, 0.90), freejoint=True, object_id_override="Cup|-00.20|+00.90|+01.45")
        _register_asset(worldbody, objects, "SoapBottle", 1, (0.45, 1.45, 0.93), freejoint=True)
        _register_asset(worldbody, objects, "SprayBottle", 1, (0.65, 1.45, 0.94), freejoint=True)
        _register_asset(worldbody, objects, "SoapBar", 1, (-0.45, 1.45, 0.86), freejoint=True)
        _register_asset(worldbody, objects, "ToiletPaper", 1, (-0.85, 1.40, 0.90), freejoint=True)
        _register_asset(worldbody, objects, "Towel", 1, (0.0, 1.65, 0.87), freejoint=True)
        _register_asset(worldbody, objects, "HandTowel", 1, (-0.65, 1.65, 0.86), freejoint=True)
        _register_asset(worldbody, objects, "Cloth", 1, (0.35, 1.65, 0.86), freejoint=True)
        _register_asset(worldbody, objects, "Candle", 1, (0.75, 1.65, 0.895), freejoint=True)
        _register_asset(worldbody, objects, "Plunger", 1, (-1.55, 1.60, 0.225), freejoint=True)
        _register_asset(worldbody, objects, "ScrubBrush", 1, (1.15, 0.80, 0.03), freejoint=True)

        return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.0, -0.8, 0.0), 0.0, 0.0, objects, ET.tostring(mujoco_el, encoding="unicode"))

    rng = random.Random(4000 + idx)
    half_x = round(rng.uniform(1.8, 2.3), 2)
    half_y = round(rng.uniform(1.8, 2.3), 2)
    mujoco_el, worldbody = _base_mjcf(scene_name, half_x, half_y, floor_rgb1="0.88 0.90 0.92", floor_rgb2="0.80 0.84 0.88", agent_count=agent_count)
    objects = {}

    cy = half_y - 0.5
    _register_asset(worldbody, objects, "CounterTop", 1, (0.0, cy, 0.42), surface_z=0.84)
    _add_cabinet(worldbody, objects, 1, (-0.4, cy - 0.41, 0.42))
    _register_asset(worldbody, objects, "Sink", 1, (0.0, cy, 0.84), surface_z=0.88)
    _register_asset(worldbody, objects, "SinkBasin", 1, (0.0, cy, 0.86), surface_z=0.86)
    _register_asset(worldbody, objects, "Faucet", 1, (0.0, cy + 0.22, 0.96))
    _register_asset(worldbody, objects, "Mirror", 1, (0.0, half_y - 0.05, 1.35))
    _register_asset(worldbody, objects, "Toilet", 1, (rng.choice([-1.2, 1.2]), cy, 0.22))
    _register_asset(worldbody, objects, "Bathtub", 1, (rng.choice([-1.3, 1.3]), -0.2, 0.25), surface_z=0.50)
    _register_asset(worldbody, objects, "GarbageCan", 1, (rng.choice([-1.2, 1.2]), 0.6, 0.20))
    _add_light_switch(worldbody, objects, half_x)

    counter_items = ["Bottle", "Cup", "SoapBottle", "SprayBottle", "SoapBar", "ToiletPaper", "Towel", "HandTowel", "Candle", "Cloth"]
    _place_items_on_surface(worldbody, objects, rng, counter_items, (0.0, cy), (0.8, 0.25), 0.84, 1)
    _register_asset(worldbody, objects, "Plunger", 1, (-half_x + 0.35, cy, 0.225), freejoint=True)
    _register_asset(worldbody, objects, "ScrubBrush", 1, (half_x - 0.35, 0.6, 0.03), freejoint=True)

    return SceneSpec(scene_name, (-half_x, half_x, -half_y, half_y), (0.0, -half_y + 0.8, 0.0), 0.0, 0.0, objects, ET.tostring(mujoco_el, encoding="unicode"))


def ithor_scenes(
    include_kitchens: bool = True,
    include_living_rooms: bool = True,
    include_bedrooms: bool = True,
    include_bathrooms: bool = True,
) -> List[str]:
    """Return all 120 standard iTHOR scene names filtered by room category."""
    scenes: List[str] = []
    if include_kitchens:
        scenes.extend(f"FloorPlan{i}" for i in range(1, 31))
    if include_living_rooms:
        scenes.extend(f"FloorPlan{i}" for i in range(201, 231))
    if include_bedrooms:
        scenes.extend(f"FloorPlan{i}" for i in range(301, 331))
    if include_bathrooms:
        scenes.extend(f"FloorPlan{i}" for i in range(401, 431))
    return scenes


def list_scenes() -> List[str]:
    """Return all 120 built-in iTHOR scene names."""
    return ithor_scenes()


def _to_pretty_xml(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def build_scene(scene: str, agent_count: int = 1) -> SceneSpec:
    """Build a SceneSpec from any of the 120 iTHOR FloorPlan names or an MJCF XML path."""
    m = _FLOORPLAN_RE.match(scene)
    if m:
        num = int(m.group(1))
        if 1 <= num <= 30:
            return _build_kitchen(num, agent_count=agent_count)
        if 201 <= num <= 230:
            return _build_living_room(num, agent_count=agent_count)
        if 301 <= num <= 330:
            return _build_bedroom(num, agent_count=agent_count)
        if 401 <= num <= 430:
            return _build_bathroom(num, agent_count=agent_count)
        raise ValueError(f"Unknown FloorPlan number: {scene}. Valid ranges: 1-30, 201-230, 301-330, 401-430.")

    if scene.endswith(".unity"):
        from mujoco_ai2thor.unity_importer import parse_unity_scene

        scene_p = Path(scene)
        assets_dir = next((p for p in scene_p.parents if p.name == "Assets"), None)
        return parse_unity_scene(scene_p, assets_dir=assets_dir)

    if scene.endswith(".json"):
        from mujoco_ai2thor.metadata_importer import parse_metadata_json

        return parse_metadata_json(Path(scene))

    with open(scene, "r", encoding="utf-8") as f:
        xml = f.read()
    start_pos = (0.0, 0.0, 0.0)
    try:
        root = ET.fromstring(xml)
        wb = root.find("worldbody")
        if wb is not None:
            for b in wb.findall("body"):
                if b.get("name") == "robot_base" and b.get("pos"):
                    px, py, pz = [float(v) for v in b.get("pos", "0 0 0").split()]
                    start_pos = (px, py, pz)
                    break
    except ET.ParseError:
        pass
    return SceneSpec(
        scene_name=scene,
        room_bounds=(-5.0, 5.0, -5.0, 5.0),
        agent_start_pos=start_pos,
        agent_start_yaw=0.0,
        agent_start_horizon=0.0,
        objects={},
        xml=xml,
    )
