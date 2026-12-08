"""Run an allenai/molmospaces iTHOR MJCF scene in Python MuJoCo."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import mujoco.viewer

ITHOR_SCENES_DIR = Path(__file__).resolve().parent / "assets" / "mujoco" / "scenes" / "ithor"


def resolve_scene_path(scene: str) -> Path:
    """Resolve a scene name or path to an existing MJCF XML file."""
    candidate = Path(scene)
    if candidate.is_file():
        return candidate

    names = [scene]
    if not scene.endswith(".xml"):
        names.append(f"{scene}.xml")
    if not scene.endswith("_physics") and not scene.endswith("_physics.xml"):
        names.append(f"{scene}_physics.xml")

    for name in names:
        path = ITHOR_SCENES_DIR / name
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Scene '{scene}' not found in {ITHOR_SCENES_DIR}. Use --list to see available scenes."
    )


def list_scenes() -> list[str]:
    """Return sorted list of available iTHOR scene XML filenames."""
    if not ITHOR_SCENES_DIR.is_dir():
        return []
    return sorted(p.name for p in ITHOR_SCENES_DIR.glob("*.xml"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an iTHOR MJCF scene in MuJoCo.")
    parser.add_argument(
        "scene",
        nargs="?",
        default="FloorPlan1_physics.xml",
        help="Scene name (e.g. FloorPlan1, FloorPlan1_physics.xml) or path to an XML file.",
    )
    parser.add_argument("--list", action="store_true", help="List available iTHOR scenes and exit.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Step the simulation headlessly instead of opening the interactive viewer.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of simulation steps to run in --headless mode (default: 100).",
    )
    args = parser.parse_args()

    if args.list:
        scenes = list_scenes()
        print(f"Found {len(scenes)} scene(s) in {ITHOR_SCENES_DIR}:")
        for s in scenes:
            print(f"  {s}")
        return

    xml_path = resolve_scene_path(args.scene)
    print(f"Loading scene: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    print(f"Loaded model: {model.nbody} bodies, {model.ngeom} geoms, {model.njnt} joints")

    if args.headless:
        mujoco.mj_step(model, data, nstep=args.steps)
        print(f"Stepped {args.steps} steps (sim time: {data.time:.4f}s)")
    else:
        mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
