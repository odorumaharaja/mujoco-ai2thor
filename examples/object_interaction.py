"""Object interaction sample: open/close articulated furniture and pick/place objects."""

from __future__ import annotations

from mujoco_ai2thor import CloudRendering, Controller


def move_to_interactable_pose(controller: Controller, object_id: str) -> bool:
    """Teleport to the closest reachable pose facing *object_id*."""
    poses = controller.step("GetInteractablePoses", objectId=object_id).metadata["actionReturn"]
    if not poses:
        return False
    pose = poses[0]
    ev = controller.step(
        "Teleport",
        position=pose,
        rotation={"x": 0.0, "y": pose["rotation"], "z": 0.0},
    )
    return bool(ev.metadata["lastActionSuccess"])


def main() -> None:
    with Controller(platform=CloudRendering, scene="FloorPlan1") as controller:
        # 1. Open and close an articulated object (e.g. cabinet, drawer, dishwasher)
        openables = [o for o in controller.last_event.metadata["objects"] if o["openable"]]
        if openables:
            target = openables[0]
            print(f"Target openable: {target['objectId']} ({target['objectType']})")
            if move_to_interactable_pose(controller, target["objectId"]):
                ev = controller.step("OpenObject", objectId=target["objectId"], openness=0.85)
                print("OpenObject:", ev.metadata["lastActionSuccess"], "isOpen:", ev.get_object(target["objectId"])["isOpen"])

                ev = controller.step("CloseObject", objectId=target["objectId"])
                print("CloseObject:", ev.metadata["lastActionSuccess"], "isOpen:", ev.get_object(target["objectId"])["isOpen"])

        # 2. Pick up, move in hand, and drop a movable object
        pickupables = sorted(
            (o for o in controller.last_event.metadata["objects"] if o["pickupable"]),
            key=lambda o: o["distance"],
        )
        if pickupables:
            item = pickupables[0]
            print(f"Target pickupable: {item['objectId']} ({item['objectType']})")
            if move_to_interactable_pose(controller, item["objectId"]):
                ev = controller.step("PickupObject", objectId=item["objectId"])
                print("PickupObject:", ev.metadata["lastActionSuccess"], "held:", [o["objectId"] for o in ev.metadata["inventoryObjects"]])

                ev = controller.step("MoveHeldObjectAhead", moveMagnitude=0.1)
                print("MoveHeldObjectAhead:", ev.metadata["lastActionSuccess"])

                ev = controller.step("DropHandObject")
                print("DropHandObject:", ev.metadata["lastActionSuccess"], "held:", [o["objectId"] for o in ev.metadata["inventoryObjects"]])


if __name__ == "__main__":
    main()
