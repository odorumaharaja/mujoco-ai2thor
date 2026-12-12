"""Tests for the MuJoCo-backed AI2-THOR clone."""

from __future__ import annotations

import unittest

from mujoco_ai2thor import Controller, Event
from mujoco_ai2thor.metrics import vector_distance
from mujoco_ai2thor.platform import CloudRendering


class TestAI2ThorClone(unittest.TestCase):
    def test_dropin_controller_and_rendering(self) -> None:
        with Controller(
            platform=CloudRendering,
            scene="FloorPlan1",
            width=320,
            height=240,
            renderDepthImage=True,
            renderInstanceSegmentation=True,
        ) as ctrl:
            ev = ctrl.last_event
            self.assertIsInstance(ev, Event)
            self.assertTrue(ev.metadata["lastActionSuccess"])
            self.assertEqual(ev.frame.shape, (240, 320, 3))
            self.assertIsNotNone(ev.depth_frame)
            self.assertEqual(ev.depth_frame.shape, (240, 320))
            self.assertIsNotNone(ev.instance_segmentation_frame)
            self.assertEqual(ev.instance_segmentation_frame.shape, (240, 320, 3))
            self.assertIsNotNone(ev.instance_detections2D)
            self.assertGreater(len(ctrl.ithor_scenes()), 0)

    def test_navigation_and_crouch(self) -> None:
        with Controller(scene="FloorPlan1", width=160, height=120) as ctrl:
            p0 = ctrl.last_event.metadata["agent"]["position"]
            # AI2-THOR yaw: 0=+Z, RotateRight increases yaw, RotateLeft decreases yaw
            ev = ctrl.step("RotateRight", degrees=90)
            self.assertTrue(ev.metadata["lastActionSuccess"])
            self.assertAlmostEqual(ev.metadata["agent"]["rotation"]["y"], 90.0)

            ev = ctrl.step("RotateLeft", degrees=90)
            self.assertAlmostEqual(ev.metadata["agent"]["rotation"]["y"], 0.0)

            # AI2-THOR horizon: LookDown increases cameraHorizon, LookUp decreases it
            ev = ctrl.step("LookDown", degrees=30)
            self.assertAlmostEqual(ev.metadata["agent"]["cameraHorizon"], 30.0)
            ev = ctrl.step("LookUp", degrees=15)
            self.assertAlmostEqual(ev.metadata["agent"]["cameraHorizon"], 15.0)

            # MoveAhead at yaw=0 moves along +Z in AI2-THOR (Y-up) coordinates
            pos_before = ev.metadata["agent"]["position"]
            ev = ctrl.step("MoveAhead", moveMagnitude=0.25)
            if ev.metadata["lastActionSuccess"]:
                pos_after = ev.metadata["agent"]["position"]
                self.assertGreater(pos_after["z"], pos_before["z"])
                self.assertAlmostEqual(pos_after["x"], pos_before["x"], places=4)

            ev = ctrl.step("Crouch")
            self.assertFalse(ev.metadata["agent"]["isStanding"])
            self.assertLess(ev.metadata["agent"]["position"]["y"], p0["y"])

            ev = ctrl.step("Stand")
            self.assertTrue(ev.metadata["agent"]["isStanding"])

            ev = ctrl.step("GetReachablePositions")
            positions = ev.metadata["actionReturn"]
            self.assertGreater(len(positions), 10)
            self.assertGreater(vector_distance(positions[0], positions[-1]), 0.0)

    def test_manipulation_and_articulation(self) -> None:
        with Controller(scene="FloorPlan1", width=160, height=120) as ctrl:
            # Find an openable object and teleport near it
            openables = [o for o in ctrl.last_event.metadata["objects"] if o["openable"]]
            self.assertGreater(len(openables), 0)
            target_open = openables[0]
            ev = ctrl.step("OpenObject", objectId=target_open["objectId"], openness=0.8)
            if not ev.metadata["lastActionSuccess"]:
                # Move within reach via GetInteractablePoses
                poses_ev = ctrl.step("GetInteractablePoses", objectId=target_open["objectId"])
                poses = poses_ev.metadata["actionReturn"]
                if poses:
                    ctrl.step(
                        "Teleport",
                        position=poses[0],
                        rotation={"x": 0, "y": poses[0]["rotation"], "z": 0},
                    )
                    ev = ctrl.step("OpenObject", objectId=target_open["objectId"], openness=0.8)
            self.assertTrue(ev.metadata["lastActionSuccess"])
            self.assertTrue(ev.get_object(target_open["objectId"])["isOpen"])

            ev = ctrl.step("CloseObject", objectId=target_open["objectId"])
            self.assertTrue(ev.metadata["lastActionSuccess"])
            self.assertFalse(ev.get_object(target_open["objectId"])["isOpen"])

            # Find a pickupable object and pick/drop it
            pickupables = [o for o in ctrl.last_event.metadata["objects"] if o["pickupable"]]
            self.assertGreater(len(pickupables), 0)
            target_pick = min(pickupables, key=lambda o: o["distance"])
            poses_ev = ctrl.step("GetInteractablePoses", objectId=target_pick["objectId"])
            poses = poses_ev.metadata["actionReturn"]
            if poses:
                ctrl.step("Teleport", position=poses[0])
            ev = ctrl.step("PickupObject", objectId=target_pick["objectId"])
            self.assertTrue(ev.metadata["lastActionSuccess"])
            self.assertEqual(len(ev.metadata["inventoryObjects"]), 1)

            ev = ctrl.step("MoveHeldObjectAhead", moveMagnitude=0.1)
            self.assertTrue(ev.metadata["lastActionSuccess"])

            ev = ctrl.step("DropHandObject")
            self.assertTrue(ev.metadata["lastActionSuccess"])
            self.assertEqual(len(ev.metadata["inventoryObjects"]), 0)


if __name__ == "__main__":
    unittest.main()
