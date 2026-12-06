"""Sample output generator for each iTHOR floor category (or all 120 FloorPlans)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from mujoco_ai2thor import Controller, ithor_scenes


def _depth_to_uint8(depth: np.ndarray, max_dist: float = 6.0) -> np.ndarray:
    """Normalize float32 depth (meters) to grayscale uint8 for visualization."""
    clipped = np.clip(depth, 0.0, max_dist)
    norm = (1.0 - clipped / max_dist) * 255.0
    return norm.astype(np.uint8)


def render_floors(scenes: List[str], out_dir: Path, width: int = 480, height: int = 360) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    with Controller(
        scene=scenes[0],
        width=width,
        height=height,
        renderDepthImage=True,
        renderInstanceSegmentation=True,
    ) as controller:
        for i, scene_name in enumerate(scenes):
            ev = controller.last_event if i == 0 else controller.reset(scene_name)
            scene_dir = out_dir / scene_name
            scene_dir.mkdir(parents=True, exist_ok=True)

            Image.fromarray(ev.frame).save(scene_dir / "rgb.png")
            panels = [ev.frame]
            if ev.depth_frame is not None:
                depth_u8 = _depth_to_uint8(ev.depth_frame)
                Image.fromarray(depth_u8).save(scene_dir / "depth.png")
                panels.append(np.stack([depth_u8] * 3, axis=-1))
            if ev.instance_segmentation_frame is not None:
                Image.fromarray(ev.instance_segmentation_frame).save(scene_dir / "segmentation.png")
                panels.append(ev.instance_segmentation_frame)
            Image.fromarray(np.concatenate(panels, axis=1)).save(scene_dir / "overview.png")

            obj_types = sorted({obj["objectType"] for obj in ev.metadata["objects"]})
            info = {
                "scene": scene_name,
                "agent_position": ev.metadata["agent"]["position"],
                "object_count": len(ev.metadata["objects"]),
                "object_types": obj_types,
            }
            summary.append(info)
            print(f"[{scene_name}] objects={info['object_count']} types={obj_types}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(scenes)} floor sample(s) to {out_dir.resolve()}")
    print(f"Summary written to {summary_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render sample outputs for iTHOR FloorPlans in MuJoCo.")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="Specific FloorPlan names to render (e.g. --scenes FloorPlan5 FloorPlan205).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Render all 120 FloorPlans (default: 4 representative floors: FloorPlan1, 201, 301, 401).",
    )
    parser.add_argument("--out", type=Path, default=Path("example_outputs/floors"), help="Output directory.")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args()

    if args.scenes:
        scenes = args.scenes
    elif args.all:
        scenes = ithor_scenes()
    else:
        scenes = ["FloorPlan1", "FloorPlan201", "FloorPlan301", "FloorPlan401"]
    render_floors(scenes, args.out, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
