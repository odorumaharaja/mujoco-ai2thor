"""Render sample views across different iTHOR room categories."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from mujoco_ai2thor import CloudRendering, Controller

SAMPLE_SCENES = [
    ("kitchen", "FloorPlan1"),
    ("living_room", "FloorPlan201"),
    ("bedroom", "FloorPlan301"),
    ("bathroom", "FloorPlan401"),
]


def main() -> None:
    out_dir = Path("demo_output/examples")
    out_dir.mkdir(parents=True, exist_ok=True)

    with Controller(platform=CloudRendering, scene="FloorPlan1", width=640, height=480) as controller:
        available = set(controller.ithor_scenes())
        for room_type, scene_name in SAMPLE_SCENES:
            if scene_name not in available:
                print(f"Skipping {scene_name} (not found)")
                continue
            ev = controller.reset(scene_name)
            ev = controller.step("LookDown", degrees=10)
            out_path = out_dir / f"{room_type}_{scene_name}.png"
            Image.fromarray(ev.frame).save(out_path)
            print(
                f"Saved {out_path} | objects={len(ev.metadata['objects'])} | "
                f"visible={sum(1 for o in ev.metadata['objects'] if o['visible'])}"
            )


if __name__ == "__main__":
    main()
