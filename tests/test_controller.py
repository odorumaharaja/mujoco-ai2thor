"""Comprehensive tests for mujoco_ai2thor."""

from __future__ import annotations

import numpy as np
import pytest

from mujoco_ai2thor import Controller, Event, ithor_scenes, list_scenes
from mujoco_ai2thor.assets import ASSET_CATALOG
from mujoco_ai2thor.scenes import build_scene


def test_list_scenes():
    scenes = list_scenes()
    assert len(scenes) == 120
    assert len(ithor_scenes(include_kitchens=True, include_living_rooms=False, include_bedrooms=False, include_bathrooms=False)) == 30
    assert len(ithor_scenes(include_kitchens=False, include_living_rooms=True, include_bedrooms=False, include_bathrooms=False)) == 30
    assert len(ithor_scenes(include_kitchens=False, include_living_rooms=False, include_bedrooms=True, include_bathrooms=False)) == 30
    assert len(ithor_scenes(include_kitchens=False, include_living_rooms=False, include_bedrooms=False, include_bathrooms=True)) == 30
    assert "FloorPlan1" in scenes
    assert "FloorPlan30" in scenes
    assert "FloorPlan201" in scenes
    assert "FloorPlan230" in scenes
    assert "FloorPlan301" in scenes
    assert "FloorPlan330" in scenes
    assert "FloorPlan401" in scenes
    assert "FloorPlan430" in scenes


def test_asset_catalog_size():
    assert len(ASSET_CATALOG) >= 55


def test_controller_init_and_rendering():
    with Controller(
        scene="FloorPlan1",
        width=160,
        height=120,
        renderDepthImage=True,
        renderInstanceSegmentation=True,
    ) as c:
        ev = c.last_event
        assert isinstance(ev, Event)
        assert ev.metadata["lastAction"] == "Initialize"
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.frame is not None
        assert ev.frame.shape == (120, 160, 3)
        assert ev.frame.dtype == np.uint8
        assert ev.cv2img is not None and ev.cv2img.shape == (120, 160, 3)
        assert ev.depth_frame is not None
        assert ev.depth_frame.shape == (120, 160)
        assert ev.depth_frame.dtype == np.float32
        assert ev.instance_segmentation_frame is not None
        assert ev.instance_segmentation_frame.shape == (120, 160, 3)
        assert len(ev.metadata["objects"]) > 0


def test_navigation_and_collision():
    with Controller(scene="FloorPlan1", width=128, height=128) as c:
        start_pos = dict(c.last_event.metadata["agent"]["position"])

        ev = c.step("MoveAhead")
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.metadata["agent"]["position"]["z"] > start_pos["z"]

        ev = c.step({"action": "RotateRight"})
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.metadata["agent"]["rotation"]["y"] == pytest.approx(90.0)

        ev = c.step("LookDown")
        assert ev.metadata["agent"]["cameraHorizon"] == pytest.approx(30.0)
        ev = c.step("LookUp")
        assert ev.metadata["agent"]["cameraHorizon"] == pytest.approx(0.0)

        ev = c.step("Crouch")
        assert ev.metadata["agent"]["isStanding"] is False
        assert ev.metadata["agent"]["position"]["y"] == pytest.approx(Controller.CROUCHING_EYE_HEIGHT)
        ev = c.step("Stand")
        assert ev.metadata["agent"]["isStanding"] is True
        assert ev.metadata["agent"]["position"]["y"] == pytest.approx(Controller.STANDING_EYE_HEIGHT)

        # Walking repeatedly into the wall should eventually be blocked
        blocked = False
        for _ in range(25):
            ev = c.step("MoveAhead")
            if not ev.metadata["lastActionSuccess"]:
                blocked = True
                break
        assert blocked, "Agent should be blocked by room wall"


def test_teleport_and_reachable_positions():
    with Controller(scene="FloorPlan1", width=96, height=96) as c:
        ev = c.step("GetReachablePositions")
        positions = ev.metadata["actionReturn"]
        assert isinstance(positions, list)
        assert len(positions) > 10

        target = positions[0]
        ev = c.step("Teleport", position=target, rotation={"x": 0, "y": 180, "z": 0}, horizon=15.0)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.metadata["agent"]["position"]["x"] == pytest.approx(target["x"], abs=1e-4)
        assert ev.metadata["agent"]["position"]["z"] == pytest.approx(target["z"], abs=1e-4)
        assert ev.metadata["agent"]["rotation"]["y"] == pytest.approx(180.0)
        assert ev.metadata["agent"]["cameraHorizon"] == pytest.approx(15.0)


def test_pickup_put_drop_throw_physics():
    with Controller(scene="FloorPlan1", width=128, height=128) as c:
        apple = c.last_event.objects_by_type("Apple")[0]
        apple_id = apple["objectId"]
        counter = c.last_event.objects_by_type("CounterTop")[0]
        counter_id = counter["objectId"]

        # Move close to the dining table where the apple sits
        c.step("Teleport", position={"x": -0.7, "y": 0.9, "z": -0.35}, rotation={"x": 0, "y": 0, "z": 0})
        ev = c.step("PickupObject", objectId=apple_id)
        assert ev.metadata["lastActionSuccess"] is True, ev.metadata["errorMessage"]
        assert ev.get_object(apple_id)["isPickedUp"] is True

        # Move near counter and put the apple onto CounterTop
        c.step("Teleport", position={"x": 0.0, "y": 0.9, "z": 1.1}, rotation={"x": 0, "y": 0, "z": 0})
        ev = c.step("PutObject", objectId=counter_id)
        assert ev.metadata["lastActionSuccess"] is True, ev.metadata["errorMessage"]
        placed_apple = ev.get_object(apple_id)
        assert placed_apple["isPickedUp"] is False
        # Apple should rest near counter surface height (~0.84 + radius)
        assert placed_apple["position"]["y"] > 0.75

        # Pick up again and drop onto the floor via MuJoCo gravity
        ev = c.step("PickupObject", objectId=apple_id, forceAction=True)
        assert ev.metadata["lastActionSuccess"] is True
        ev = c.step("DropHandObject")
        assert ev.metadata["lastActionSuccess"] is True
        dropped_apple = ev.get_object(apple_id)
        assert dropped_apple["isPickedUp"] is False
        assert dropped_apple["position"]["y"] < 0.75

        # Pick up and throw
        ev = c.step("PickupObject", objectId=apple_id, forceAction=True)
        assert ev.metadata["lastActionSuccess"] is True
        ev = c.step("ThrowObject", moveMagnitude=150.0)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(apple_id)["isPickedUp"] is False


def test_open_close_and_toggle():
    with Controller(scene="FloorPlan1", width=128, height=128) as c:
        fridge = c.last_event.objects_by_type("Fridge")[0]
        fridge_id = fridge["objectId"]
        mw = c.last_event.objects_by_type("Microwave")[0]
        mw_id = mw["objectId"]

        # Teleport near fridge & microwave
        c.step("Teleport", position={"x": 1.2, "y": 0.9, "z": 1.1}, rotation={"x": 0, "y": 45, "z": 0})
        ev = c.step("OpenObject", objectId=fridge_id, openness=1.0)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(fridge_id)["isOpen"] is True

        ev = c.step("CloseObject", objectId=fridge_id)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(fridge_id)["isOpen"] is False

        ev = c.step("ToggleObjectOn", objectId=mw_id)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(mw_id)["isToggled"] is True

        ev = c.step("ToggleObjectOff", objectId=mw_id)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(mw_id)["isToggled"] is False


@pytest.mark.parametrize("scene_name", ["FloorPlan1", "FloorPlan201", "FloorPlan301", "FloorPlan401"])
def test_all_builtin_scenes_reset(scene_name: str):
    with Controller(scene=scene_name, width=96, height=96) as c:
        assert c.last_event.metadata["sceneName"] == scene_name
        assert c.last_event.frame.shape == (96, 96, 3)
        ev = c.reset(scene_name)
        assert ev.metadata["lastActionSuccess"] is True


def test_object_state_actions_and_fast_mode():
    # Test renderImage=False (AI2-THOR 2.7.0 style fast metadata-only stepping)
    with Controller(scene="FloorPlan1", renderImage=False) as c:
        assert c.last_event.frame is None
        apple = c.last_event.objects_by_type("Apple")[0]
        mug = c.last_event.objects_by_type("Mug")[0]

        ev = c.step("SliceObject", objectId=apple["objectId"], forceAction=True)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(apple["objectId"])["isSliced"] is True

        ev = c.step("CookObject", objectId=apple["objectId"], forceAction=True)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(apple["objectId"])["isCooked"] is True

        ev = c.step("DirtyObject", objectId=mug["objectId"], forceAction=True)
        assert ev.get_object(mug["objectId"])["isDirty"] is True
        ev = c.step("CleanObject", objectId=mug["objectId"], forceAction=True)
        assert ev.get_object(mug["objectId"])["isDirty"] is False

        ev = c.step("FillObjectWithLiquid", objectId=mug["objectId"], fillLiquid="coffee", forceAction=True)
        assert ev.get_object(mug["objectId"])["isFilledWithLiquid"] is True
        assert ev.get_object(mug["objectId"])["fillLiquid"] == "coffee"
        ev = c.step("EmptyLiquidFromObject", objectId=mug["objectId"], forceAction=True)
        assert ev.get_object(mug["objectId"])["isFilledWithLiquid"] is False

        ev = c.step("BreakObject", objectId=mug["objectId"], forceAction=True)
        assert ev.get_object(mug["objectId"])["isBroken"] is True

        before_pos = dict(ev.get_object(mug["objectId"])["position"])
        ev = c.step("PushObject", objectId=mug["objectId"], moveMagnitude=150.0, forceAction=True)
        assert ev.metadata["lastActionSuccess"] is True
        after_pos = ev.get_object(mug["objectId"])["position"]
        assert after_pos != before_pos


def test_all_120_floorplans_compile_in_mujoco():
    import mujoco

    for scene_name in ithor_scenes():
        spec = build_scene(scene_name)
        model = mujoco.MjModel.from_xml_string(spec.xml)
        assert model.nbody > 0
        assert len(spec.objects) >= 5


def test_robot_arm_and_third_party_camera():
    with Controller(scene="FloorPlan1", agentMode="arm", width=128, height=96) as c:
        ev = c.step(
            "AddThirdPartyCamera",
            position={"x": 1.6, "y": 1.8, "z": -1.6},
            rotation={"x": 20.0, "y": 325.0, "z": 0.0},
        )
        assert ev.metadata["lastActionSuccess"] is True
        assert len(ev.third_party_camera_frames) == 1
        assert ev.third_party_camera_frames[0].shape == (96, 128, 3)

        ev = c.step("SetRobotJoints", lift=0.20, shoulder=0.3, elbow=-0.5, gripper=0.02)
        assert ev.metadata["lastActionSuccess"] is True

        ev = c.step("MoveArm", position={"x": 0.0, "y": 0.80, "z": 0.45})
        assert ev.metadata["lastActionSuccess"] is True

        apple_id = ev.objects_by_type("Apple")[0]["objectId"]
        ev = c.step("PickupObject", objectId=apple_id, forceAction=True)
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(apple_id)["isPickedUp"] is True

        ev = c.step("DropHandObject")
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(apple_id)["isPickedUp"] is False


def test_video_recording(tmp_path):
    mp4_path = tmp_path / "test.mp4"
    gif_path = tmp_path / "test.gif"
    with Controller(scene="FloorPlan1", agentMode="arm", width=96, height=72) as c:
        c.step("AddThirdPartyCamera")
        c.start_recording(physics_stride=10)
        c.step("MoveAhead")
        c.step("SetRobotJoints", lift=0.15, shoulder=0.2)
        frames = c.stop_recording(str(mp4_path), fps=15, view="both")
        assert len(frames) >= 2
        assert frames[0].shape == (72, 192, 3)
        assert mp4_path.exists() and mp4_path.stat().st_size > 0

        from mujoco_ai2thor.video import save_video

        save_video(frames, gif_path, fps=15)
        assert gif_path.exists() and gif_path.stat().st_size > 0


def test_smart_llm_multi_agent_compatibility():
    from mujoco_ai2thor.controller import Controller as ThorController

    with ThorController(scene="FloorPlan1", width=96, height=72, agentCount=2) as c:
        ev = c.last_event
        assert len(ev.events) == 2

        # TeleportFull for both agents (SMART-LLM pattern)
        ev = c.step(
            action="TeleportFull",
            position={"x": -0.7, "y": 0.9, "z": -0.55},
            rotation={"x": 0.0, "y": 0.0, "z": 0.0},
            horizon=15.0,
            standing=True,
            agentId=0,
        )
        assert ev.events[0].metadata["lastActionSuccess"] is True

        ev = c.step(
            action="TeleportFull",
            position={"x": 0.0, "y": 0.9, "z": 1.1},
            rotation={"x": 0.0, "y": 0.0, "z": 0.0},
            horizon=15.0,
            standing=True,
            agentId=1,
        )
        assert ev.events[1].metadata["lastActionSuccess"] is True

        # Verify SMART-LLM expected metadata fields
        apple = ev.objects_by_type("Apple")[0]
        mug = ev.objects_by_type("Mug")[0]
        assert "axisAlignedBoundingBox" in apple
        assert "center" in apple["axisAlignedBoundingBox"]
        assert "size" in apple["axisAlignedBoundingBox"]
        assert "parentReceptacles" in apple
        assert "receptacleObjectIds" in apple

        # Agent 0 picks up Apple, Agent 1 picks up Mug independently
        ev = c.step(action="PickupObject", objectId=apple["objectId"], agentId=0, forceAction=True)
        assert ev.events[0].metadata["lastActionSuccess"] is True
        ev = c.step(action="PickupObject", objectId=mug["objectId"], agentId=1, forceAction=True)
        assert ev.events[1].metadata["lastActionSuccess"] is True

        assert ev.get_object(apple["objectId"])["isPickedUp"] is True
        assert ev.get_object(mug["objectId"])["isPickedUp"] is True


def test_lamma_p_receptacles_and_pddl_postconditions():
    """Verify LaMMA-P style multi-agent PDDL postconditions (parentReceptacles, receptacleObjectIds)."""
    with Controller(scene="FloorPlan1", width=96, height=72, agentCount=2) as c:
        ev = c.last_event
        apple = ev.objects_by_type("Apple")[0]
        table = ev.objects_by_type("DiningTable")[0]
        counter = ev.objects_by_type("CounterTop")[0]

        # Initially Apple rests on DiningTable
        assert table["objectId"] in apple["parentReceptacles"]
        assert apple["objectId"] in table["receptacleObjectIds"]

        # Agent 0 picks up Apple -> leaves DiningTable
        ev = c.step(action="PickupObject", objectId=apple["objectId"], agentId=0, forceAction=True)
        assert ev.get_object(apple["objectId"])["parentReceptacles"] == []
        assert apple["objectId"] not in ev.get_object(table["objectId"])["receptacleObjectIds"]

        # Agent 0 places Apple onto CounterTop -> updates both parentReceptacles and receptacleObjectIds
        ev = c.step(action="PutObject", objectId=counter["objectId"], agentId=0, forceAction=True)
        assert ev.metadata["lastActionSuccess"] is True
        assert counter["objectId"] in ev.get_object(apple["objectId"])["parentReceptacles"]
        assert apple["objectId"] in ev.get_object(counter["objectId"])["receptacleObjectIds"]


def test_canonical_ithor_objects_present_across_all_120_scenes():
    kitchen_req = {
        "CounterTop", "DiningTable", "Fridge", "Drawer", "Cabinet", "Microwave",
        "Toaster", "CoffeeMachine", "Sink", "SinkBasin", "Faucet", "StoveBurner",
        "LightSwitch", "GarbageCan", "Apple", "Tomato", "Knife", "ButterKnife",
        "Pot", "Pan", "Mug", "Plate", "Bowl",
    }
    living_req = {
        "Sofa", "ArmChair", "CoffeeTable", "SideTable", "TVStand", "Television",
        "FloorLamp", "LightSwitch", "Book", "Laptop", "RemoteControl", "Pillow",
    }
    bedroom_req = {
        "Bed", "Desk", "Dresser", "Chair", "DeskLamp", "Mirror", "LightSwitch",
        "Pillow", "Book", "AlarmClock", "CellPhone", "Pen",
    }
    bathroom_req = {
        "CounterTop", "Cabinet", "Sink", "SinkBasin", "Faucet", "Mirror",
        "Toilet", "Bathtub", "LightSwitch", "SoapBottle", "ToiletPaper", "Towel",
    }

    for name in ithor_scenes(include_kitchens=True, include_living_rooms=False, include_bedrooms=False, include_bathrooms=False):
        types = {s.object_type for s in build_scene(name).objects.values()}
        assert kitchen_req.issubset(types), f"{name} missing {kitchen_req - types}"

    for name in ithor_scenes(include_kitchens=False, include_living_rooms=True, include_bedrooms=False, include_bathrooms=False):
        types = {s.object_type for s in build_scene(name).objects.values()}
        assert living_req.issubset(types), f"{name} missing {living_req - types}"

    for name in ithor_scenes(include_kitchens=False, include_living_rooms=False, include_bedrooms=True, include_bathrooms=False):
        types = {s.object_type for s in build_scene(name).objects.values()}
        assert bedroom_req.issubset(types), f"{name} missing {bedroom_req - types}"

    for name in ithor_scenes(include_kitchens=False, include_living_rooms=False, include_bedrooms=False, include_bathrooms=True):
        types = {s.object_type for s in build_scene(name).objects.values()}
        assert bathroom_req.issubset(types), f"{name} missing {bathroom_req - types}"


def test_ai2thor_preconditions_and_sliced_spawning():
    """Verify strict AI2-THOR preconditions (without forceAction) and AppleSliced spawning."""
    with Controller(scene="FloorPlan1", width=128, height=96) as c:
        ev = c.last_event
        apple = ev.objects_by_type("Apple")[0]
        knife = ev.objects_by_type("Knife")[0]
        mug = ev.objects_by_type("Mug")[0]
        burner = ev.objects_by_type("StoveBurner")[0]
        faucet = ev.objects_by_type("Faucet")[0]
        fridge = ev.objects_by_type("Fridge")[0]

        # 1. SliceObject fails without holding a Knife/ButterKnife
        c.step("Teleport", position={"x": -0.7, "y": 0.9, "z": -0.55})
        ev = c.step("SliceObject", objectId=apple["objectId"])
        assert ev.metadata["lastActionSuccess"] is False

        # Pick up Knife -> SliceObject succeeds and spawns AppleSliced pieces
        ev = c.step("PickupObject", objectId=knife["objectId"])
        assert ev.metadata["lastActionSuccess"] is True
        ev = c.step("SliceObject", objectId=apple["objectId"])
        assert ev.metadata["lastActionSuccess"] is True
        slices = ev.objects_by_type("AppleSliced")
        assert len(slices) == 2
        assert ev.get_object(apple["objectId"])["isSliced"] is True
        c.step("DropHandObject")

        # Pick up one AppleSliced piece and place on StoveBurner
        ev = c.step("PickupObject", objectId=slices[0]["objectId"])
        assert ev.metadata["lastActionSuccess"] is True
        c.step("Teleport", position={"x": 0.05, "y": 0.9, "z": 1.15})
        ev = c.step("PutObject", objectId=burner["objectId"])
        assert ev.metadata["lastActionSuccess"] is True

        # 2. CookObject fails when StoveBurner is OFF, succeeds when ON
        ev = c.step("CookObject", objectId=slices[0]["objectId"])
        assert ev.metadata["lastActionSuccess"] is False
        c.step("ToggleObjectOn", objectId=burner["objectId"])
        ev = c.step("CookObject", objectId=slices[0]["objectId"])
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(slices[0]["objectId"])["isCooked"] is True

        # 3. CleanObject & FillObjectWithLiquid require active Faucet/Sink nearby (or sponge)
        c.step("DirtyObject", objectId=mug["objectId"], forceAction=True)
        c.step("Teleport", position={"x": -1.15, "y": 0.9, "z": 1.15})
        ev = c.step("CleanObject", objectId=mug["objectId"], forceAction=False)
        assert ev.metadata["lastActionSuccess"] is False
        c.step("ToggleObjectOn", objectId=faucet["objectId"])
        ev = c.step("CleanObject", objectId=mug["objectId"])
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(mug["objectId"])["isDirty"] is False
        ev = c.step("FillObjectWithLiquid", objectId=mug["objectId"], fillLiquid="water")
        assert ev.metadata["lastActionSuccess"] is True
        assert ev.get_object(mug["objectId"])["isFilledWithLiquid"] is True

        # 4. Closed receptacle blocks PutObject until OpenObject is called
        c.step("PickupObject", objectId=mug["objectId"])
        c.step("Teleport", position={"x": 1.2, "y": 0.9, "z": 1.1})
        ev = c.step("PutObject", objectId=fridge["objectId"])
        assert ev.metadata["lastActionSuccess"] is False
        c.step("OpenObject", objectId=fridge["objectId"])
        ev = c.step("PutObject", objectId=fridge["objectId"])
        assert ev.metadata["lastActionSuccess"] is True


def test_multi_robot_bodies_rendered_simultaneously():
    """Verify agentCount=2 with agentMode='arm' creates and positions 2 distinct robot bodies."""
    with Controller(scene="FloorPlan1", agentCount=2, agentMode="arm", width=96, height=72) as c:
        assert len(c._robot_mocap_ids) == 2
        assert all(mid >= 0 for mid in c._robot_mocap_ids)
        pos0 = c._data.mocap_pos[c._robot_mocap_ids[0]].copy()
        pos1 = c._data.mocap_pos[c._robot_mocap_ids[1]].copy()
        assert not np.allclose(pos0, pos1)
        assert pos0[2] == pytest.approx(0.0)
        assert pos1[2] == pytest.approx(0.0)

        # Independent arm joint actuation for Robot 1
        ev = c.step("SetRobotJoints", lift=0.25, shoulder=0.4, agentId=1)
        assert ev.events[1].metadata["lastActionSuccess"] is True
