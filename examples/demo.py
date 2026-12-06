"""Example script demonstrating mujoco-ai2thor navigation, manipulation, and rendering."""

from __future__ import annotations

from pathlib import Path
from PIL import Image

from mujoco_ai2thor import Controller, list_scenes


def main() -> None:
    print("Available scenes:", list_scenes())
    out_dir = Path("example_outputs")
    out_dir.mkdir(exist_ok=True)

    with Controller(
        scene="FloorPlan1",
        width=640,
        height=480,
        renderDepthImage=True,
        renderInstanceSegmentation=True,
    ) as controller:
        ev = controller.last_event
        Image.fromarray(ev.frame).save(out_dir / "01_init.png")
        print("Initial agent position:", ev.metadata["agent"]["position"])

        # Look at dining table and pick up the apple
        controller.step("Teleport", position={"x": -0.7, "y": 0.9, "z": -0.35}, rotation={"x": 0, "y": 0, "z": 0}, horizon=20.0)
        Image.fromarray(controller.last_event.frame).save(out_dir / "02_table.png")

        apple_id = controller.last_event.objects_by_type("Apple")[0]["objectId"]
        ev = controller.step("PickupObject", objectId=apple_id)
        print("Pickup Apple:", ev.metadata["lastActionSuccess"])
        Image.fromarray(ev.frame).save(out_dir / "03_holding_apple.png")

        # Move to counter and place the apple
        controller.step("Teleport", position={"x": 0.0, "y": 0.9, "z": 1.1}, rotation={"x": 0, "y": 0, "z": 0}, horizon=15.0)
        counter_id = controller.last_event.objects_by_type("CounterTop")[0]["objectId"]
        ev = controller.step("PutObject", objectId=counter_id)
        print("Put Apple on CounterTop:", ev.metadata["lastActionSuccess"])
        Image.fromarray(ev.frame).save(out_dir / "04_placed_apple.png")
        Image.fromarray(ev.instance_segmentation_frame).save(out_dir / "05_segmentation.png")

    print(f"Saved rendered frames to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
