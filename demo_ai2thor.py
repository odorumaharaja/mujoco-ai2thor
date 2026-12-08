"""Demo script for the custom MuJoCo-backed AI2-THOR Controller."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from mujoco_ai2thor import Controller, list_scenes


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a self-contained AI2-THOR demo on MuJoCo.")
    parser.add_argument("--scene", default="FloorPlan1", help="iTHOR scene name (default: FloorPlan1)")
    parser.add_argument(
        "--output-dir",
        default="demo_output",
        help="Directory to save rendered PNG frames and GIF (default: demo_output)",
    )
    parser.add_argument("--list", action="store_true", help="List available scenes and exit.")
    args = parser.parse_args()

    if args.list:
        scenes = list_scenes()
        print(f"Available scenes ({len(scenes)}): {', '.join(scenes[:10])} ...")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Image.Image] = []

    def record(step_idx: int, label: str, event) -> None:
        agent = event.metadata["agent"]
        pos = agent["position"]
        yaw = agent["rotation"]["y"]
        pitch = agent["cameraHorizon"]
        vis_objs = [o["objectType"] for o in event.metadata["objects"] if o["visible"]]
        print(
            f"[{step_idx:02d}] {label:20s} | ok={str(event.metadata['lastActionSuccess']):5s} | "
            f"pos=({pos['x']:+.2f}, {pos['y']:+.2f}, {pos['z']:+.2f}) yaw={yaw:5.1f} pitch={pitch:5.1f} | "
            f"visible={len(vis_objs)} {vis_objs[:5]}"
        )
        img = Image.fromarray(event.frame)
        img.save(out_dir / f"step_{step_idx:02d}_{label.split()[0]}.png")
        frames.append(img)

    with Controller(scene=args.scene, width=640, height=480, renderDepthImage=True) as ctrl:
        step_idx = 0
        record(step_idx, "Initialize", ctrl.last_event)

        ev = ctrl.step("GetReachablePositions")
        reachable = ev.metadata.get("actionReturn", [])
        print(f"Reachable positions in {args.scene}: {len(reachable)}")

        for action, kwargs in [
            ("LookDown", {"degrees": 15}),
            ("RotateLeft", {"degrees": 45}),
            ("MoveAhead", {}),
            ("RotateLeft", {"degrees": 90}),
            ("MoveAhead", {}),
            ("RotateRight", {"degrees": 90}),
        ]:
            step_idx += 1
            ev = ctrl.step(action, **kwargs)
            record(step_idx, action, ev)

        # Try interacting with the nearest openable object
        openables = sorted(
            (o for o in ctrl.last_event.metadata["objects"] if o["openable"]),
            key=lambda o: o["distance"],
        )
        if openables:
            target = openables[0]
            step_idx += 1
            ev = ctrl.step("OpenObject", objectId=target["objectId"], openness=0.9)
            record(step_idx, f"OpenObject({target['objectType']})", ev)

            step_idx += 1
            ev = ctrl.step("CloseObject", objectId=target["objectId"])
            record(step_idx, f"CloseObject({target['objectType']})", ev)

        # Try picking up and dropping the nearest pickupable object
        pickupables = sorted(
            (o for o in ctrl.last_event.metadata["objects"] if o["pickupable"]),
            key=lambda o: o["distance"],
        )
        if pickupables:
            target = pickupables[0]
            step_idx += 1
            ev = ctrl.step("PickupObject", objectId=target["objectId"])
            record(step_idx, f"Pickup({target['objectType']})", ev)

            step_idx += 1
            ev = ctrl.step("RotateLeft", degrees=45)
            record(step_idx, "RotateWithObject", ev)

            step_idx += 1
            ev = ctrl.step("DropHandObject")
            record(step_idx, "DropHandObject", ev)

        if ctrl.last_event.depth_frame is not None:
            d = ctrl.last_event.depth_frame
            print(f"Depth frame shape: {d.shape}, min={d.min():.2f}m, max={d.max():.2f}m")

    if frames:
        gif_path = out_dir / "ai2thor_demo.gif"
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=450,
            loop=0,
        )
        print(f"Saved {len(frames)} frames and GIF to {out_dir}/")


if __name__ == "__main__":
    main()
