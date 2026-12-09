"""Visualization demo for MuJoCo-backed AI2-THOR: RGB + Depth + Top-down Map + HUD."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from mujoco_ai2thor import Controller

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def colorize_depth(depth: np.ndarray, max_depth: float = 5.0) -> np.ndarray:
    """Convert metric depth (H, W) into an RGB heatmap (H, W, 3) uint8."""
    norm = np.clip(depth / max_depth, 0.0, 1.0)
    # Invert so closer objects are warmer/brighter
    v = 1.0 - norm
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def render_topdown_with_agent(
    ctrl: Controller,
    renderer: mujoco.Renderer,
    size: int = 480,
) -> Image.Image:
    """Render an overhead view of the room and draw the agent pose marker."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cx, cy = float(ctrl.model.stat.center[0]), float(ctrl.model.stat.center[1])
    extent = max(4.0, float(ctrl.model.stat.extent) * 0.75)
    cam.lookat[:] = [cx, cy, 0.5]
    cam.distance = extent
    cam.azimuth = -90.0
    cam.elevation = -89.9

    # Temporarily hide ceiling geoms so the overhead camera sees inside the room
    ceiling_ids = [
        i
        for i in range(ctrl.model.ngeom)
        if "ceiling" in ctrl.model.body(ctrl.model.geom_bodyid[i]).name.lower()
    ]
    saved_rgba = ctrl.model.geom_rgba[ceiling_ids].copy() if ceiling_ids else None
    if ceiling_ids:
        ctrl.model.geom_rgba[ceiling_ids, 3] = 0.0
    try:
        renderer.update_scene(ctrl.data, camera=cam)
        top_img = Image.fromarray(renderer.render().copy())
    finally:
        if ceiling_ids and saved_rgba is not None:
            ctrl.model.geom_rgba[ceiling_ids] = saved_rgba

    # Project agent (x, y) into top-down image pixel coordinates
    fovy_rad = math.radians(ctrl.model.vis.global_.fovy)
    half_h_world = extent * math.tan(fovy_rad / 2.0)
    half_w_world = half_h_world  # square renderer

    ax = ctrl.last_event.metadata["agent"]["position"]["x"]
    ay = ctrl.last_event.metadata["agent"]["position"]["z"]
    yaw_deg = ctrl.last_event.metadata["agent"]["rotation"]["y"]

    px = int(size / 2.0 + ((ax - cx) / half_w_world) * (size / 2.0))
    py = int(size / 2.0 - ((ay - cy) / half_h_world) * (size / 2.0))

    draw = ImageDraw.Draw(top_img)
    r = 8
    draw.ellipse((px - r, py - r, px + r, py + r), fill=(255, 60, 60), outline=(255, 255, 255), width=2)
    yaw_rad = math.radians(yaw_deg)
    hx = px + int(20 * math.cos(yaw_rad))
    hy = py - int(20 * math.sin(yaw_rad))
    draw.line((px, py, hx, hy), fill=(255, 230, 50), width=3)
    return top_img


def compose_dashboard(
    ctrl: Controller,
    top_renderer: mujoco.Renderer,
    step_idx: int,
    label: str,
) -> Image.Image:
    """Compose RGB | Depth | Top-Down Map + HUD into a single PIL Image."""
    ev = ctrl.last_event
    rgb_img = Image.fromarray(ev.frame)
    depth_rgb = (
        colorize_depth(ev.depth_frame)
        if ev.depth_frame is not None
        else np.zeros_like(ev.frame)
    )
    depth_img = Image.fromarray(depth_rgb)
    top_img = render_topdown_with_agent(ctrl, top_renderer, size=rgb_img.height)

    hud_h = 84
    total_w = rgb_img.width + depth_img.width + top_img.width
    canvas = Image.new("RGB", (total_w, rgb_img.height + hud_h), (24, 26, 32))
    canvas.paste(rgb_img, (0, 0))
    canvas.paste(depth_img, (rgb_img.width, 0))
    canvas.paste(top_img, (rgb_img.width + depth_img.width, 0))

    draw = ImageDraw.Draw(canvas)
    # Panel titles
    draw.rectangle((0, 0, 155, 24), fill=(0, 0, 0))
    draw.text((8, 6), "First-Person RGB", fill=(255, 255, 255))
    draw.rectangle((rgb_img.width, 0, rgb_img.width + 135, 24), fill=(0, 0, 0))
    draw.text((rgb_img.width + 8, 6), "Depth Heatmap", fill=(255, 255, 255))
    draw.rectangle((rgb_img.width + depth_img.width, 0, total_w, 24), fill=(0, 0, 0))
    draw.text((rgb_img.width + depth_img.width + 8, 6), "Top-Down Map (Agent)", fill=(255, 255, 255))

    # HUD bar at bottom
    agent = ev.metadata["agent"]
    pos = agent["position"]
    yaw = agent["rotation"]["y"]
    pitch = agent["cameraHorizon"]
    held = [o["objectType"] for o in ev.metadata["inventoryObjects"]]
    vis = [o["objectType"] for o in ev.metadata["objects"] if o["visible"]]

    y0 = rgb_img.height + 10
    status = "OK" if ev.metadata["lastActionSuccess"] else f"FAIL ({ev.metadata['errorMessage']})"
    draw.text(
        (14, y0),
        f"Scene: {ev.metadata['sceneName']}   Step {step_idx:02d}: {label}   Status: {status}",
        fill=(120, 230, 150) if ev.metadata["lastActionSuccess"] else (255, 110, 110),
    )
    draw.text(
        (14, y0 + 22),
        f"Agent Pos: ({pos['x']:+.2f}, {pos['y']:+.2f}, {pos['z']:+.2f})   Yaw: {yaw:.1f} deg   Pitch: {pitch:.1f} deg   Held: {held or 'None'}",
        fill=(230, 230, 235),
    )
    draw.text(
        (14, y0 + 44),
        f"Visible Objects ({len(vis)}): {', '.join(vis[:10]) if vis else 'None'}",
        fill=(180, 200, 240),
    )
    return canvas


def run_interactive_viewer(scene: str) -> None:
    """Launch MuJoCo's interactive 3D viewer with keyboard AI2-THOR controls."""
    import mujoco.viewer

    with Controller(scene=scene, width=480, height=360, renderDepthImage=False) as ctrl:
        print("Interactive MuJoCo viewer launched.")
        print("Controls in terminal or viewer: close the viewer window to exit.")
        mujoco.viewer.launch(ctrl.model, ctrl.data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual AI2-THOR MuJoCo demo (RGB + Depth + Map).")
    parser.add_argument("--scene", default="FloorPlan1", help="iTHOR scene name (default: FloorPlan1)")
    parser.add_argument(
        "--output-dir",
        default="demo_output/visual",
        help="Output directory for dashboard frames and GIF",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive 3D MuJoCo viewer (requires GUI display)",
    )
    args = parser.parse_args()

    if args.interactive:
        run_interactive_viewer(args.scene)
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panels: list[Image.Image] = []

    with Controller(scene=args.scene, width=480, height=360, renderDepthImage=True) as ctrl:
        top_renderer = mujoco.Renderer(ctrl.model, height=360, width=360)
        try:
            actions: list[tuple[str, dict]] = [
                ("Pass", {}),
                ("LookDown", {"degrees": 15}),
                ("RotateLeft", {"degrees": 45}),
                ("MoveAhead", {}),
                ("RotateLeft", {"degrees": 90}),
                ("MoveAhead", {}),
                ("RotateRight", {"degrees": 90}),
            ]

            for idx, (act, kw) in enumerate(actions):
                if idx > 0:
                    ctrl.step(act, **kw)
                label = "Initialize" if idx == 0 else act
                img = compose_dashboard(ctrl, top_renderer, idx, label)
                img.save(out_dir / f"frame_{idx:02d}.png")
                panels.append(img)

            # Pick up nearest pickupable object if within reach
            pickupables = sorted(
                (o for o in ctrl.last_event.metadata["objects"] if o["pickupable"]),
                key=lambda o: o["distance"],
            )
            if pickupables:
                target = pickupables[0]
                for act, kw, lbl in [
                    ("PickupObject", {"objectId": target["objectId"]}, f"Pickup({target['objectType']})"),
                    ("RotateLeft", {"degrees": 45}, "RotateWithObject"),
                    ("DropHandObject", {}, "DropHandObject"),
                ]:
                    ctrl.step(act, **kw)
                    idx = len(panels)
                    img = compose_dashboard(ctrl, top_renderer, idx, lbl)
                    img.save(out_dir / f"frame_{idx:02d}.png")
                    panels.append(img)
        finally:
            top_renderer.close()

    if panels:
        gif_path = out_dir / "visual_demo.gif"
        panels[0].save(
            gif_path,
            save_all=True,
            append_images=panels[1:],
            duration=500,
            loop=0,
        )
        print(f"Saved {len(panels)} dashboard frames and {gif_path}")


if __name__ == "__main__":
    main()
