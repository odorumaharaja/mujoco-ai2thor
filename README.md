# mujoco-ai2thor

A lightweight, pure-Python embodied AI simulator that implements the [AI2-THOR](https://github.com/allenai/ai2thor) Python API (`Controller`, `Event`, `step()`, `reset()`, `metadata`, `frame`, `depth_frame`, `instance_segmentation_frame`) on top of the **[MuJoCo](https://github.com/google-deepmind/mujoco)** physics engine.

No Unity binary, X11 display server, or IPC bridge is required — everything runs in-process with MuJoCo and headless EGL rendering.

## Features

- **AI2-THOR Compatible Python API**:
  - `Controller(scene="FloorPlan1", width=300, height=300, renderDepthImage=True, renderInstanceSegmentation=True)`
  - `controller.step("MoveAhead")` / `controller.step({"action": "PickupObject", "objectId": ...})`
  - `event.frame` (RGB), `event.cv2img` (BGR), `event.depth_frame` (metric depth in meters), `event.instance_segmentation_frame`, `event.instance_masks`, `event.instance_detections2D`, `event.third_party_camera_frames`
  - `event.metadata` (`agent`, `objects`, `lastAction`, `lastActionSuccess`, `errorMessage`, `actionReturn`)
- **All 120 iTHOR FloorPlans with Canonical Object Sets**:
  - `FloorPlan1`–`FloorPlan30` (30 Kitchens), `FloorPlan201`–`FloorPlan230` (30 Living Rooms), `FloorPlan301`–`FloorPlan330` (30 Bedrooms), `FloorPlan401`–`FloorPlan430` (30 Bathrooms)
  - Every scene includes the canonical iTHOR fixtures, appliances, and interactive items for its room category (`CounterTop`, `SinkBasin`, `Faucet`, `StoveBurner`, `LightSwitch`, `Fridge`, `Microwave`, `Knife`, `ButterKnife`, `Pot`, `Pan`, etc.)
  - Filterable via `Controller.ithor_scenes(...)` or `ithor_scenes(...)`, plus support for loading custom MuJoCo MJCF `.xml` files
- **75+ AI2-THOR 3D Assets, Preconditions & Object Splitting**:
  - Full MuJoCo physics: gravity, friction, collisions, articulated `hinge`/`slide` joints, and `freejoint` dynamics
  - AI2-THOR-accurate preconditions (overridable with `forceAction=True`): `SliceObject` requires a `Knife`/`ButterKnife` and dynamically spawns physical `<Type>Sliced` / `EggCracked` sub-objects (`AppleSliced`, `BreadSliced`, etc.); `CookObject` requires an active `StoveBurner`/`Microwave`/`Toaster`; `CleanObject` requires an active `Faucet`/`Sink` or `DishSponge`/`Cloth`; `FillObjectWithLiquid` requires an active `Faucet`/`Sink`; and `PickupObject`/`PutObject` respect closed `openable` receptacles
- **Embodied Mobile Manipulator Robots (`agentMode="arm"`)**:
  - Articulated mobile base, lift carriage, 2-DOF arm (`SetRobotJoints` / `MoveArm` with 2-link IK), parallel gripper, and third-party observer camera (`AddThirdPartyCamera`)
  - With `agentCount > 1`, all `N` color-coded robots (Blue, Orange, Green, Purple) are simulated and rendered simultaneously in the scene
- **Multi-Agent, SMART-LLM & LaMMA-P Compatible (`agentCount > 1`)**:
  - Supports multi-robot task planning frameworks such as **[SMART-LLM](https://github.com/SMARTlab-IU/SMART-LLM)** and **[LaMMA-P](https://github.com/tasl-lab/LaMMA-P)** (`agentCount`, `agentId`, `event.events`, `TeleportFull`, `GetReachablePositions`, `axisAlignedBoundingBox`, `parentReceptacles`, `receptacleObjectIds`, `AddThirdPartyCamera`, and object state actions)
- **Fast Training & MP4 Video Recording**:
  - Zero-IPC in-process execution and `renderImage=False` mode for fast metadata/physics-only stepping
  - Smooth physics-step video recording (`controller.start_recording()` / `controller.stop_recording("out.mp4")`)

## Installation

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Or with `pip`:

```bash
pip install -e ".[video]"
```

## Quick Start

```python
from mujoco_ai2thor import Controller

with Controller(
    scene="FloorPlan1",
    width=640,
    height=480,
    renderDepthImage=True,
    renderInstanceSegmentation=True,
) as controller:
    event = controller.step("MoveAhead")
    print(event.metadata["agent"]["position"])
    print(event.frame.shape)  # (480, 640, 3)

    apple_id = event.objects_by_type("Apple")[0]["objectId"]
    controller.step("PickupObject", objectId=apple_id, forceAction=True)
    controller.step("DropHandObject")
```

## Examples

- **Basic Navigation & Manipulation**:
  ```bash
  PYTHONPATH=. .venv/bin/python examples/demo.py
  ```
- **Sample Renders Across Floor Categories** (`--scenes FloorPlan5 FloorPlan205` for specific floors, or `--all` for all 120 FloorPlans; saves RGB, Depth, Segmentation, and combined `overview.png`):
  ```bash
  PYTHONPATH=. .venv/bin/python examples/render_all_floors.py
  ```
- **Mobile Manipulator Robot (FPV + 3PV Images)**:
  ```bash
  PYTHONPATH=. .venv/bin/python examples/robot_demo.py
  ```
- **Robot Video Recording (MP4)**:
  ```bash
  PYTHONPATH=. .venv/bin/python examples/robot_video.py
  ```
- **Multi-Agent SMART-LLM / LaMMA-P Scenario (2 Robots + MP4)**:
  ```bash
  PYTHONPATH=. .venv/bin/python examples/multi_agent_scenario.py
  ```

## Supported Actions

- **Navigation & Camera**: `MoveAhead`, `MoveBack`, `MoveLeft`, `MoveRight`, `RotateLeft`, `RotateRight`, `LookUp`, `LookDown`, `Crouch`, `Stand`, `Teleport`, `TeleportFull`, `GetReachablePositions`
- **Object Manipulation & States**: `PickupObject`, `PutObject`, `DropHandObject`, `ThrowObject`, `OpenObject`, `CloseObject`, `ToggleObjectOn`, `ToggleObjectOff`, `SliceObject`, `BreakObject`, `CookObject`, `DirtyObject`, `CleanObject`, `FillObjectWithLiquid`, `EmptyLiquidFromObject`, `PushObject`, `PullObject`
- **Robot & Observer**: `SetRobotJoints`, `MoveArm`, `AddThirdPartyCamera`
- **Multi-Agent & Lifecycle**: `Initialize` (with `agentCount`), `agentId` parameter on `step()`, `Pass`, `Done`, `reset()`, `stop()`

## Using with SMART-LLM & LaMMA-P

`mujoco-ai2thor` supports multi-agent execution for **[SMART-LLM](https://github.com/SMARTlab-IU/SMART-LLM)** and **[LaMMA-P](https://github.com/tasl-lab/LaMMA-P)** without Unity. In those repositories' execution scripts, replace the AI2-THOR import:

```python
# Before:
# from ai2thor.controller import Controller

# After:
from mujoco_ai2thor.controller import Controller
```

`Controller(scene="FloorPlan1", agentCount=2)` exposes `event.events[agent_id]`, `TeleportFull`, `GetReachablePositions`, `AddThirdPartyCamera`, `axisAlignedBoundingBox`, dynamic `parentReceptacles` / `receptacleObjectIds` containment tracking (for PDDL postcondition verification in LaMMA-P), and all object interaction/state actions (`PickupObject`, `PutObject`, `OpenObject`, `CloseObject`, `SliceObject`, `CleanObject`, `ToggleObjectOn`, etc.). See [Architecture & Design Document](docs/architecture.md) for details.

## Documentation

- [Architecture & Design Document](docs/architecture.md)

## Running Tests

```bash
PYTHONPATH=. .venv/bin/pytest -v
```

## License

This project is licensed under the **Apache License, Version 2.0** — see the [LICENSE](LICENSE) file for details.

**Third-Party Licenses:**
- **[AI2-THOR](https://github.com/allenai/ai2thor)** (Allen Institute for AI) is subject to its own Apache 2.0 license.
- **[MuJoCo](https://github.com/google-deepmind/mujoco)** (Google DeepMind) is subject to its own Apache 2.0 license.
