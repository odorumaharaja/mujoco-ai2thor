"""Basic navigation and sensor observation sample using mujoco_ai2thor."""

from __future__ import annotations

from mujoco_ai2thor import CloudRendering, Controller


def main() -> None:
    with Controller(
        platform=CloudRendering,
        scene="FloorPlan1",
        width=640,
        height=480,
        renderDepthImage=True,
        renderInstanceSegmentation=True,
    ) as controller:
        # Query reachable positions on the floor
        reachable = controller.step("GetReachablePositions").metadata["actionReturn"]
        print(f"Scene: {controller.scene_name} | Reachable positions: {len(reachable)}")

        # Execute a short navigation sequence
        for action, kwargs in [
            ("LookDown", {"degrees": 15}),
            ("RotateLeft", {"degrees": 45}),
            ("MoveAhead", {}),
            ("RotateRight", {"degrees": 90}),
            ("MoveAhead", {}),
        ]:
            event = controller.step(action, **kwargs)
            pos = event.metadata["agent"]["position"]
            visible = [o["objectType"] for o in event.metadata["objects"] if o["visible"]]
            print(
                f"{action:12s} | ok={event.metadata['lastActionSuccess']} | "
                f"pos=({pos['x']:+.2f}, {pos['y']:+.2f}, {pos['z']:+.2f}) | "
                f"visible={visible[:6]}"
            )

        # Inspect rendered outputs on the final event
        print("RGB shape:", event.frame.shape)
        if event.depth_frame is not None:
            print(
                f"Depth shape: {event.depth_frame.shape} "
                f"(min={event.depth_frame.min():.2f}m, max={event.depth_frame.max():.2f}m)"
            )
        if event.instance_detections2D is not None:
            print("2D detections:", list(event.instance_detections2D.keys())[:8])


if __name__ == "__main__":
    main()
