"""End-to-end conversion & visualization pipeline (Method 1: Unity YAML / Method 2: Metadata JSON).

Examples:
  # Method 2 with a built-in sample metadata JSON (no Unity required):
  PYTHONPATH=. .venv/bin/python examples/convert_and_visualize.py --sample-meta

  # Method 2 with dumped AI2-THOR metadata JSON files:
  PYTHONPATH=. .venv/bin/python examples/convert_and_visualize.py --json-dir thor_metadata

  # Method 1 with allenai/ai2thor Unity Assets:
  PYTHONPATH=. .venv/bin/python examples/convert_and_visualize.py --unity-dir /tmp/ai2thor/unity/Assets --scenes FloorPlan1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from mujoco_ai2thor import Controller
from mujoco_ai2thor.metadata_importer import parse_metadata_json
from mujoco_ai2thor.unity_importer import index_unity_guids, parse_unity_scene


def _create_sample_metadata_json(out_path: Path) -> Path:
    """Export a sample AI2-THOR-format metadata JSON from built-in FloorPlan1 for testing Method 2."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Controller(scene="FloorPlan1", renderImage=False) as c:
        ev = c.last_event
        # Add axisAlignedBoundingBox if missing, matching AI2-THOR's dump format
        payload = {
            "sceneName": "FloorPlan1",
            "agent": ev.metadata["agent"],
            "objects": ev.metadata["objects"],
        }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def _visualize_scene(
    scene_input: Path,
    out_dir: Path,
    width: int = 640,
    height: int = 480,
) -> None:
    scene_out = out_dir / scene_input.stem.replace("_physics", "")
    scene_out.mkdir(parents=True, exist_ok=True)

    with Controller(
        scene=str(scene_input),
        agentMode="arm",
        width=width,
        height=height,
        renderDepthImage=True,
        renderInstanceSegmentation=True,
        rotateStepDegrees=5.0,
        physicsStepCount=2,
    ) as c:
        c.step(
            "AddThirdPartyCamera",
            position={"x": 2.0, "y": 2.2, "z": -2.0},
            rotation={"x": 25.0, "y": 320.0, "z": 0.0},
            fieldOfView=70.0,
        )

        ev = c.last_event
        panels = []
        if ev.frame is not None:
            Image.fromarray(ev.frame).save(scene_out / "01_rgb.png")
            panels.append(ev.frame)
        if ev.depth_frame is not None:
            depth_u8 = ((1.0 - np.clip(ev.depth_frame, 0.0, 6.0) / 6.0) * 255).astype(np.uint8)
            Image.fromarray(depth_u8).save(scene_out / "01_depth.png")
            panels.append(np.stack([depth_u8] * 3, axis=-1))
        if ev.instance_segmentation_frame is not None:
            Image.fromarray(ev.instance_segmentation_frame).save(scene_out / "01_seg.png")
            panels.append(ev.instance_segmentation_frame)
        if ev.third_party_camera_frames:
            Image.fromarray(ev.third_party_camera_frames[0]).save(scene_out / "01_3pv.png")
            panels.append(ev.third_party_camera_frames[0])
        if panels:
            Image.fromarray(np.concatenate(panels, axis=1)).save(scene_out / "overview.png")

        c.start_recording(physics_stride=2)
        # Tilt agent camera slightly downward so countertops, sink, stove, shelf, and island are in view
        c.step("LookDown", degrees=12.0)

        # Navigate the robot around the room with smooth movement + smooth 5-deg turns (actual locomotion!)
        def _update_3pv(step_idx: int) -> None:
            theta_deg = (step_idx * 2.5) % 360.0
            theta_rad = np.radians(theta_deg)
            cam_x = float(2.4 * np.sin(theta_rad))
            cam_z = float(2.4 * np.cos(theta_rad))
            look_yaw = (theta_deg + 180.0) % 360.0
            c.step(
                "AddThirdPartyCamera",
                position={"x": cam_x, "y": 2.25, "z": cam_z},
                rotation={"x": 28.0, "y": look_yaw, "z": 0.0},
                fieldOfView=75.0,
            )

        # Smooth patrol script: walk forward, turn smoothly left/right around the room
        actions = (
            [("MoveAhead", {"moveMagnitude": 0.08})] * 14
            + [("RotateLeft", {"degrees": 5.0})] * 18
            + [("MoveAhead", {"moveMagnitude": 0.08})] * 24
            + [("RotateLeft", {"degrees": 5.0})] * 18
            + [("MoveAhead", {"moveMagnitude": 0.08})] * 30
            + [("RotateLeft", {"degrees": 5.0})] * 18
            + [("MoveAhead", {"moveMagnitude": 0.08})] * 24
            + [("RotateLeft", {"degrees": 5.0})] * 18
        )
        for step_i, (act, kwargs) in enumerate(actions):
            _update_3pv(step_i)
            res = c.step(act, **kwargs)
            # If blocked by furniture/wall during MoveAhead, turn smoothly to keep moving
            if act == "MoveAhead" and not res.metadata.get("lastActionSuccess", True):
                c.step("RotateLeft", degrees=10.0)

        # Save BOTH dedicated 1st-person moving robot video and combined [FPV | 3PV] video
        fpv_frames = list(c._recorded_fpv)
        frames = c.stop_recording(str(scene_out / "walkthrough.mp4"), fps=24, view="both")
        if fpv_frames:
            from mujoco_ai2thor.video import save_video
            save_video(fpv_frames, str(scene_out / "fpv_walkthrough.mp4"), fps=24)

    state_frames = _record_state_changes_demo(scene_input, scene_out, width=width, height=height)
    print(f"[{scene_input.name}] -> {scene_out} (frames={len(frames)}, fpv_frames={len(fpv_frames)}, state_frames={state_frames}, objects={len(ev.metadata['objects'])})")


def _record_state_changes_demo(
    scene_input: Path,
    scene_out: Path,
    width: int = 640,
    height: int = 480,
) -> int:
    """Record a dedicated MP4 showcasing Fridge, Microwave, Cabinet, StoveKnob, and Faucet state transitions."""
    from mujoco_ai2thor.video import save_video

    with Controller(
        scene=str(scene_input),
        agentMode="arm",
        width=width,
        height=height,
        physicsStepCount=1,
    ) as c:
        objs = c.last_event.metadata["objects"]

        def _by_type(t: str) -> List[dict]:
            return [o for o in objs if o["objectType"] == t]

        def _aim_3pv(pos: dict, rot: dict, fov: float = 65.0) -> None:
            c.step("AddThirdPartyCamera", position=pos, rotation=rot, fieldOfView=fov)

        def _snap() -> np.ndarray:
            ev = c.last_event
            return ev.third_party_camera_frames[0] if ev.third_party_camera_frames else ev.frame

        rec: List[np.ndarray] = []

        def _hold(n: int) -> None:
            f = _snap()
            if f is not None:
                rec.extend([f] * n)

        # 1. Fridge: smooth OpenObject (revealing interior shelves & Egg!) -> hold -> CloseObject
        fridges = _by_type("Fridge")
        if fridges:
            fid = fridges[0]["objectId"]
            fp = fridges[0]["position"]
            _aim_3pv({"x": fp["x"] + 1.55, "y": fp["y"] + 0.05, "z": fp["z"] - 0.15}, {"x": 8.0, "y": 275.0, "z": 0.0}, fov=62.0)
            _hold(12)
            for k in range(1, 19):
                c.step("OpenObject", objectId=fid, openness=k / 18.0, forceAction=True)
                rec.append(_snap())
            Image.fromarray(_snap()).save(scene_out / "state_fridge_open.png")
            _hold(16)
            for k in range(17, -1, -1):
                c.step("OpenObject" if k > 0 else "CloseObject", objectId=fid, openness=k / 18.0, forceAction=True)
                rec.append(_snap())
            _hold(10)

        # 2. Microwave: Open -> Close -> ToggleObjectOn (warm glow) -> ToggleObjectOff
        mws = _by_type("Microwave")
        if mws:
            mid = mws[0]["objectId"]
            mp = mws[0]["position"]
            _aim_3pv({"x": mp["x"] + 0.35, "y": mp["y"] + 0.05, "z": mp["z"] + 1.45}, {"x": 8.0, "y": 192.0, "z": 0.0})
            _hold(10)
            for k in range(1, 16):
                c.step("OpenObject", objectId=mid, openness=k / 15.0, forceAction=True)
                rec.append(_snap())
            _hold(12)
            for k in range(14, -1, -1):
                c.step("OpenObject" if k > 0 else "CloseObject", objectId=mid, openness=k / 15.0, forceAction=True)
                rec.append(_snap())
            _hold(8)
            c.step("ToggleObjectOn", objectId=mid, forceAction=True)
            Image.fromarray(_snap()).save(scene_out / "state_microwave_on.png")
            _hold(20)
            c.step("ToggleObjectOff", objectId=mid, forceAction=True)
            _hold(10)

        # 3. Cabinet: smooth OpenObject (picking cabinet containing WineBottle/Cup/Plate!) -> hold -> CloseObject
        cabs = _by_type("Cabinet")
        if cabs:
            # Prefer upper south-wall cabinet_3 (contains WineBottle) for clear interior visibility
            cab = next((o for o in cabs if o["position"]["z"] < -2.0 and o["position"]["y"] > 1.5 and o["position"]["x"] < -0.5), cabs[0])
            cid = cab["objectId"]
            cp = cab["position"]
            _aim_3pv({"x": cp["x"] + 0.15, "y": cp["y"] - 0.10, "z": cp["z"] + 1.45}, {"x": 5.0, "y": 185.0, "z": 0.0})
            _hold(10)
            for k in range(1, 16):
                c.step("OpenObject", objectId=cid, openness=k / 15.0, forceAction=True)
                rec.append(_snap())
            Image.fromarray(_snap()).save(scene_out / "state_cabinet_open.png")
            _hold(18)
            for k in range(14, -1, -1):
                c.step("OpenObject" if k > 0 else "CloseObject", objectId=cid, openness=k / 15.0, forceAction=True)
                rec.append(_snap())
            _hold(10)

        # 4. StoveKnob (1..4): ignite all 4 gas burners one by one -> hold -> turn off
        knobs = _by_type("StoveKnob")
        if knobs:
            kp = knobs[0]["position"]
            _aim_3pv({"x": -0.25, "y": 1.55, "z": kp["z"] + 1.05}, {"x": 32.0, "y": 180.0, "z": 0.0})
            _hold(10)
            for kn in knobs:
                c.step("ToggleObjectOn", objectId=kn["objectId"], forceAction=True)
                _hold(10)
            Image.fromarray(_snap()).save(scene_out / "state_stove_on.png")
            _hold(20)
            for kn in knobs:
                c.step("ToggleObjectOff", objectId=kn["objectId"], forceAction=True)
                _hold(6)
            _hold(10)

        # 5. Faucet: ToggleObjectOn (water stream into sink) -> hold -> ToggleObjectOff
        faucets = _by_type("Faucet")
        if faucets:
            fa = faucets[0]
            fp = fa["position"]
            _aim_3pv({"x": fp["x"] + 1.25, "y": 1.38, "z": fp["z"] + 0.10}, {"x": 24.0, "y": 265.0, "z": 0.0})
            _hold(10)
            c.step("ToggleObjectOn", objectId=fa["objectId"], forceAction=True)
            Image.fromarray(_snap()).save(scene_out / "state_faucet_on.png")
            _hold(24)
            c.step("ToggleObjectOff", objectId=fa["objectId"], forceAction=True)
            _hold(12)

        if rec:
            save_video(rec, str(scene_out / "state_changes.mp4"), fps=24)
        return len(rec)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end AI2-THOR -> MuJoCo conversion and visualization pipeline.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--unity-dir", type=Path, help="Method 1: Path to allenai/ai2thor/unity/Assets.")
    group.add_argument("--json-dir", type=Path, help="Method 2: Directory containing dumped AI2-THOR metadata *.json files.")
    group.add_argument("--sample-meta", action="store_true", help="Method 2 demo: generate sample metadata JSON and run pipeline.")
    parser.add_argument("--scenes", nargs="+", default=None, help="Optional scene name filter (e.g. FloorPlan1 FloorPlan201).")
    parser.add_argument("--assets-dir", type=Path, default=Path("/tmp/ai2thor/unity/Assets"), help="AI2-THOR unity/Assets directory for 3D FBX mesh extraction.")
    parser.add_argument("--mjcf-dir", type=Path, default=Path("imported_mjcf_pipeline"), help="Directory for exported MJCF .xml files.")
    parser.add_argument("--out-dir", type=Path, default=Path("example_outputs/pipeline"), help="Directory for rendered outputs.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    args.mjcf_dir.mkdir(parents=True, exist_ok=True)
    inputs: List[Path] = []

    assets_dir = args.assets_dir if args.assets_dir.exists() else None

    if args.sample_meta:
        sample_json = args.mjcf_dir / "FloorPlan1_metadata.json"
        _create_sample_metadata_json(sample_json)
        spec = parse_metadata_json(sample_json, assets_dir=assets_dir)
        (args.mjcf_dir / "FloorPlan1.xml").write_text(spec.xml, encoding="utf-8")
        inputs.append(sample_json)

    elif args.json_dir is not None:
        for jfile in sorted(args.json_dir.glob("*.json")):
            if args.scenes and jfile.stem not in args.scenes:
                continue
            spec = parse_metadata_json(jfile, assets_dir=assets_dir)
            (args.mjcf_dir / f"{spec.scene_name}.xml").write_text(spec.xml, encoding="utf-8")
            inputs.append(jfile)

    elif args.unity_dir is not None:
        guid_map = index_unity_guids(args.unity_dir)
        scenes_dir = args.unity_dir / "Scenes"
        for ufile in sorted(scenes_dir.glob("FloorPlan*_physics.unity")):
            sname = ufile.stem.replace("_physics", "")
            if args.scenes and sname not in args.scenes:
                continue
            spec = parse_unity_scene(ufile, assets_dir=args.unity_dir, guid_map=guid_map)
            (args.mjcf_dir / f"{spec.scene_name}.xml").write_text(spec.xml, encoding="utf-8")
            inputs.append(ufile)

    if not inputs:
        print("No matching input scenes found.")
        return

    for inp in inputs:
        _visualize_scene(inp, args.out_dir, width=args.width, height=args.height)

    print(f"\nPipeline completed! MJCF XMLs: {args.mjcf_dir.resolve()} | Visuals: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
