"""Multi-agent household task scenario in the style of SMART-LLM & LaMMA-P.

Task:
  "Prepare breakfast: slice & cook the Apple, clean the Mug, place both on the
   CounterTop, and turn on the CoffeeMachine."

Two robots collaborate in FloorPlan1:
  - Robot 0 (agentId=0): Slices the Apple, carries it to CounterTop, cooks & places it.
  - Robot 1 (agentId=1): Picks up the Mug, cleans it, places it on CounterTop, and
    toggles the CoffeeMachine ON.
"""

from __future__ import annotations

from pathlib import Path

from mujoco_ai2thor.controller import Controller


def _find_obj(event, obj_type: str):
    matches = event.objects_by_type(obj_type)
    if not matches:
        raise RuntimeError(f"Object type {obj_type!r} not found in scene.")
    return matches[0]


def main() -> None:
    out_dir = Path("example_outputs/multi_agent")
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "multi_agent_scenario.mp4"

    with Controller(
        scene="FloorPlan1",
        width=480,
        height=360,
        agentCount=2,
        agentMode="arm",
    ) as c:
        c.step(
            action="AddThirdPartyCamera",
            position={"x": 2.0, "y": 2.1, "z": -1.9},
            rotation={"x": 26.0, "y": 322.0, "z": 0.0},
            fieldOfView=70.0,
        )
        c.start_recording(physics_stride=5)

        ev = c.last_event
        apple = _find_obj(ev, "Apple")
        mug = _find_obj(ev, "Mug")
        table = _find_obj(ev, "DiningTable")
        counter = _find_obj(ev, "CounterTop")
        coffee_machine = _find_obj(ev, "CoffeeMachine")

        print("=== Initial Symbolic State (LaMMA-P / PDDL check) ===")
        print("Apple parentReceptacles:", apple["parentReceptacles"])
        print("DiningTable receptacleObjectIds:", table["receptacleObjectIds"])

        # --- Robot 0 (Blue): Move to DiningTable, reach, slice & pick up AppleSliced ---
        c.step(
            action="TeleportFull",
            position={"x": -0.7, "y": 0.9, "z": -0.55},
            rotation={"x": 0.0, "y": 0.0, "z": 0.0},
            horizon=20.0,
            standing=True,
            agentId=0,
        )
        c.step(action="SetRobotJoints", lift=0.22, shoulder=0.30, elbow=-0.55, agentId=0)
        ev = c.step(action="SliceObject", objectId=apple["objectId"], agentId=0, forceAction=True)
        apple_slice = _find_obj(ev, "AppleSliced")
        c.step(action="PickupObject", objectId=apple_slice["objectId"], agentId=0, forceAction=True)

        # --- Robot 1 (Orange): Move to DiningTable, reach, pick up & clean Mug ---
        c.step(
            action="TeleportFull",
            position={"x": -1.35, "y": 0.9, "z": -0.55},
            rotation={"x": 0.0, "y": 15.0, "z": 0.0},
            horizon=20.0,
            standing=True,
            agentId=1,
        )
        c.step(action="SetRobotJoints", lift=0.22, shoulder=-0.25, elbow=0.45, agentId=1)
        c.step(action="DirtyObject", objectId=mug["objectId"], agentId=1, forceAction=True)
        c.step(action="PickupObject", objectId=mug["objectId"], agentId=1, forceAction=True)
        c.step(action="CleanObject", objectId=mug["objectId"], agentId=1, forceAction=True)

        # --- Robot 0: Move to CounterTop, cook & place Apple ---
        c.step(
            action="TeleportFull",
            position={"x": -0.25, "y": 0.9, "z": 1.15},
            rotation={"x": 0.0, "y": 0.0, "z": 0.0},
            horizon=15.0,
            standing=True,
            agentId=0,
        )
        c.step(action="CookObject", objectId=apple_slice["objectId"], agentId=0, forceAction=True)
        c.step(action="PutObject", objectId=counter["objectId"], agentId=0, forceAction=True)

        # --- Robot 1: Move to CounterTop, place Mug & turn on CoffeeMachine ---
        c.step(
            action="TeleportFull",
            position={"x": 0.45, "y": 0.9, "z": 1.15},
            rotation={"x": 0.0, "y": 0.0, "z": 0.0},
            horizon=15.0,
            standing=True,
            agentId=1,
        )
        c.step(action="PutObject", objectId=counter["objectId"], agentId=1, forceAction=True)
        ev = c.step(action="ToggleObjectOn", objectId=coffee_machine["objectId"], agentId=1, forceAction=True)

        frames = c.stop_recording(str(video_path), fps=15, view="both")

        # --- Verify Final PDDL Postconditions ---
        final_apple = ev.get_object(apple_slice["objectId"])
        final_mug = ev.get_object(mug["objectId"])
        final_counter = ev.get_object(counter["objectId"])
        final_cm = ev.get_object(coffee_machine["objectId"])

        print("\n=== Final Symbolic State Verification ===")
        print("AppleSliced -> cooked:", final_apple["isCooked"], "parent:", final_apple["parentReceptacles"])
        print("Mug    -> dirty:", final_mug["isDirty"], "parent:", final_mug["parentReceptacles"])
        print("CoffeeMachine -> toggled:", final_cm["isToggled"])
        print("CounterTop receptacleObjectIds:", final_counter["receptacleObjectIds"])
        print(f"\nSaved {len(frames)} frames -> {video_path}")

        assert ev.get_object(apple["objectId"])["isSliced"] is True
        assert final_apple["isCooked"] is True
        assert counter["objectId"] in final_apple["parentReceptacles"]
        assert final_mug["isDirty"] is False
        assert counter["objectId"] in final_mug["parentReceptacles"]
        assert final_cm["isToggled"] is True


if __name__ == "__main__":
    main()
