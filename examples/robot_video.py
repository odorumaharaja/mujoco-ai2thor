"""Record a smooth MP4 movie of the mobile manipulator robot in FloorPlan1."""

from __future__ import annotations

from pathlib import Path

from mujoco_ai2thor import Controller


def main() -> None:
    out_dir = Path("example_outputs/robot")
    out_dir.mkdir(parents=True, exist_ok=True)

    with Controller(
        scene="FloorPlan1",
        agentMode="arm",
        width=480,
        height=360,
        rotateStepDegrees=30.0,
    ) as controller:
        controller.step(
            "AddThirdPartyCamera",
            position={"x": 1.6, "y": 1.8, "z": -1.6},
            rotation={"x": 22.0, "y": 325.0, "z": 0.0},
            fieldOfView=65.0,
        )

        # Start smooth recording (captures FPV + 3PV every 4 physics steps)
        controller.start_recording(physics_stride=4)

        # Navigate to dining table
        controller.step("RotateLeft")
        controller.step("MoveAhead", moveMagnitude=0.35)
        controller.step("MoveAhead", moveMagnitude=0.35)
        controller.step("RotateRight")
        controller.step("MoveAhead", moveMagnitude=0.35)

        # Reach out with arm and pick up Apple
        controller.step("SetRobotJoints", lift=0.25, shoulder=0.35, elbow=-0.65, gripper=0.025)
        apple_id = controller.last_event.objects_by_type("Apple")[0]["objectId"]
        controller.step("PickupObject", objectId=apple_id, forceAction=True)
        controller.step("SetRobotJoints", gripper=-0.015)

        # Carry Apple to CounterTop
        controller.step("MoveArm", position={"x": 0.0, "y": 0.85, "z": 0.45})
        controller.step("RotateRight")
        controller.step("RotateRight")
        controller.step("MoveAhead", moveMagnitude=0.35)
        controller.step("MoveAhead", moveMagnitude=0.35)
        controller.step("RotateLeft")
        controller.step("RotateLeft")
        controller.step("MoveAhead", moveMagnitude=0.45)

        # Place Apple onto CounterTop
        counter_id = controller.last_event.objects_by_type("CounterTop")[0]["objectId"]
        controller.step("PutObject", objectId=counter_id, forceAction=True)
        controller.step("SetRobotJoints", gripper=0.025)

        mp4_path = out_dir / "robot_demo.mp4"
        frames = controller.stop_recording(str(mp4_path), fps=20, view="both")
        print(f"Recorded {len(frames)} frames -> {mp4_path}")


if __name__ == "__main__":
    main()
