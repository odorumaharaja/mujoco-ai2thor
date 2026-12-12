"""Robot MJCF/mesh asset manager for MolmoSpaces robots."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco

DEFAULT_ROBOTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "mujoco" / "robots"

ROBOT_SOURCES: dict[str, str] = {
    "rby1": "mujoco/robots/rby1/20251224",
    "rby1m": "mujoco/robots/rby1m/20251224",
    "g1": "mujoco/robots/g1/20260802",
    "franka_droid": "mujoco/robots/franka_droid/20260127",
    "franka_fr3": "mujoco/robots/franka_fr3/20260303",
    "floating_robotiq": "mujoco/robots/floating_robotiq/20260208_retry4",
    "floating_rum": "mujoco/robots/floating_rum/20251110",
}

# Mapping from standard AI2-THOR agentMode values to MolmoSpaces robots
AGENT_MODE_TO_ROBOT: dict[str, str] = {
    "default": "rby1",
    "locobot": "rby1m",
    "arm": "franka_fr3",
}


def list_available_robots() -> list[str]:
    """Return all supported MolmoSpaces robot names."""
    return sorted(ROBOT_SOURCES.keys())


def list_downloaded_robots(robots_dir: str | Path | None = None) -> list[str]:
    """Return robot names whose MJCF assets are already downloaded locally."""
    root = Path(robots_dir) if robots_dir else DEFAULT_ROBOTS_DIR
    return [name for name in list_available_robots() if resolve_robot_xml(name, root) is not None]


def resolve_robot_xml(robot_name: str, robots_dir: str | Path | None = None) -> Path | None:
    """Resolve the main MJCF XML path for *robot_name*, or None if not downloaded."""
    canonical = AGENT_MODE_TO_ROBOT.get(robot_name, robot_name)
    root = Path(robots_dir) if robots_dir else DEFAULT_ROBOTS_DIR
    robot_dir = root / canonical
    if not robot_dir.is_dir():
        return None

    direct = robot_dir / f"{canonical}.xml"
    if direct.is_file():
        return direct

    candidates = sorted(
        p
        for p in robot_dir.glob("*.xml")
        if "site_control" not in p.name and "materials" not in p.name
    )
    if candidates:
        return candidates[0]

    nested = sorted(
        p
        for p in robot_dir.rglob("*.xml")
        if "assets" not in p.parts and "site_control" not in p.name
    )
    return nested[0] if nested else None


def download_robot(
    robot_name: str,
    assets_root: str | Path | None = None,
    confirm: bool = False,
) -> Path:
    """Download and extract a MolmoSpaces robot MJCF/mesh package."""
    canonical = AGENT_MODE_TO_ROBOT.get(robot_name, robot_name)
    if canonical not in ROBOT_SOURCES:
        raise ValueError(
            f"Unknown robot '{robot_name}'. Available: {', '.join(list_available_robots())}"
        )

    import download as molmo_download

    root = Path(assets_root) if assets_root else Path(__file__).resolve().parents[2] / "assets"
    data_source_dir = ROBOT_SOURCES[canonical]
    target = root / data_source_dir
    molmo_download.download_and_extract(
        data_source_dir,
        str(target),
        revision="main",
        versioned=False,
        confirm=confirm,
    )
    xml_path = resolve_robot_xml(canonical, root / "mujoco" / "robots")
    if xml_path is None:
        raise FileNotFoundError(f"Downloaded '{canonical}' but could not locate main XML in {root}")
    return xml_path


def download_all_robots(assets_root: str | Path | None = None, confirm: bool = False) -> list[Path]:
    """Download all MolmoSpaces robot MJCF/mesh packages."""
    return [download_robot(name, assets_root=assets_root, confirm=confirm) for name in list_available_robots()]


def load_robot_visual_spec(robot_xml: str | Path) -> mujoco.MjSpec:
    """Load any MolmoSpaces robot MJCF as a rigid, collision-free visual MjSpec."""
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    for b in list(spec.bodies):
        if b.mocap:
            spec.delete(b)
    for col in (spec.actuators, spec.sensors, spec.equalities, spec.cameras, spec.joints, spec.keys):
        for item in list(col):
            spec.delete(item)
    for g in list(spec.geoms):
        if g.group == 3:
            spec.delete(g)
        else:
            g.contype = 0
            g.conaffinity = 0
            g.group = 0
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage MolmoSpaces robot MJCF/mesh assets.")
    parser.add_argument("--list", action="store_true", help="List available and downloaded robots.")
    parser.add_argument("--robot", help=f"Download a specific robot ({', '.join(list_available_robots())}).")
    parser.add_argument("--all", action="store_true", help="Download all MolmoSpaces robots.")
    args = parser.parse_args()

    if args.list:
        downloaded = set(list_downloaded_robots())
        for name in list_available_robots():
            status = "downloaded" if name in downloaded else "not downloaded"
            print(f"  {name:20s} [{status}]  ({ROBOT_SOURCES[name]})")
    elif args.all:
        paths = download_all_robots()
        print(f"Downloaded {len(paths)} robot(s).")
    elif args.robot:
        path = download_robot(args.robot)
        print(f"Downloaded {args.robot} -> {path}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
