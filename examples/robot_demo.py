"""Mobile manipulator robot demo in FloorPlan1 with first-person & third-person cameras."""

from __future__ import annotations

from pathlib import Path
from PIL import Image

from mujoco_ai2thor import Controller


def save_views(ev, out_dir: Path, step_idx: int, label: str) -> None:
    if ev.frame is not None:
        Image.fromarray(ev.frame).save(out_dir / f"{step_idx:02d}_{label}_fpv.png")
    if ev.third_party_camera_frames:
        Image.fromarray(ev.third_party_camera_frames[0]).save(out_dir / f"{step_idx:02d}_{label}_3pv.png")


def main() -> None:
    out_dir = Path("example_outputs/robot")
    out_dir.mkdir(parents=True, exist_ok=True)

    with Controller(
        scene="FloorPlan1",
        agentMode="arm",
        width=640,
        height=480,
        rotateStepDegrees=45.0,
    ) as controller:
        # Place a third-party observer camera overlooking the robot, dining table, and counter
        controller.step(
            "AddThirdPartyCamera",
            position={"x": 1.6, "y": 1.8, "z": -1.6},
            rotation={"x": 22.0, "y": 325.0, "z": 0.0},
            fieldOfView=65.0,
        )
        save_views(controller.last_event, out_dir, 1, "start")

        # 1. Navigate toward the dining table
        controller.step("RotateLeft")
        controller.step("MoveAhead")
        controller.step("MoveAhead")
        controller.step("RotateRight")
        controller.step("MoveAhead")
        save_views(controller.last_event, out_dir, 2, "at_table")

        # 2. Raise lift & extend arm toward the Apple on the table
        controller.step("SetRobotJoints", lift=0.25, shoulder=0.35, elbow=-0.65, gripper=0.025)
        save_views(controller.last_event, out_dir, 3, "reach_apple")

        # 3. Grasp / pick up the Apple and close gripper
        apple_id = controller.last_event.objects_by_type("Apple")[0]["objectId"]
        ev = controller.step("PickupObject", objectId=apple_id, forceAction=True)
        controller.step("SetRobotJoints", gripper=-0.015)
        print("Pickup Apple:", ev.metadata["lastActionSuccess"])
        save_views(controller.last_event, out_dir, 4, "holding_apple")

        # 4. Navigate to the CounterTop while carrying the Apple on the end-effector
        controller.step("MoveArm", position={"x": 0.0, "y": 0.85, "z": 0.45})
        controller.step("RotateRight")
        controller.step("MoveAhead")
        controller.step("MoveAhead")
        controller.step("RotateLeft")
        controller.step("MoveAhead")
        controller.step("MoveAhead")
        save_views(controller.last_event, out_dir, 5, "at_counter")

        # 5. Place the Apple onto the CounterTop and open gripper
        counter_id = controller.last_event.objects_by_type("CounterTop")[0]["objectId"]
        ev = controller.step("PutObject", objectId=counter_id, forceAction=True)
        controller.step("SetRobotJoints", gripper=0.025)
        print("Put Apple on CounterTop:", ev.metadata["lastActionSuccess"])
        save_views(controller.last_event, out_dir, 6, "placed_apple")

    print(f"Saved robot FPV & 3PV frames to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
