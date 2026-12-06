# Architecture & Design Document

`mujoco-ai2thor` is an in-process MuJoCo-backed reimplementation of the AI2-THOR Python simulator API. It replaces the Unity engine and HTTP/FIFO IPC layer with direct `mujoco` physics stepping and headless EGL offscreen rendering.

## 1. Repository Structure

```text
mujoco-ai2thor/
├── mujoco_ai2thor/
│   ├── __init__.py       # Auto-configures MUJOCO_GL=egl on headless Linux; exports public API
│   ├── controller.py     # AI2-THOR Controller, action dispatch, preconditions, slicing & rendering
│   ├── event.py          # Event container (frame, depth_frame, segmentation, third-party, metadata)
│   ├── scenes.py         # All 120 iTHOR FloorPlans + multi-robot MJCF builder + custom XML/Unity loader
│   ├── unity_importer.py    # Unity YAML (.unity/.prefab/.meta) parser & MuJoCo MJCF converter
│   ├── metadata_importer.py # AI2-THOR runtime metadata JSON -> MuJoCo MJCF converter
│   ├── fbx_mesh.py          # Pure-Python Kaydara Binary FBX -> UV-mapped OBJ mesh & Albedo texture extractor
│   ├── assets.py         # 75+ 3D AssetTemplates (incl. *Sliced/EggCracked) & semantic properties
│   ├── utils.py          # Y-up (AI2-THOR) <-> Z-up (MuJoCo) coordinate & camera transforms
│   └── video.py          # MP4 video recording and side-by-side frame composition
├── examples/
│   ├── demo.py                 # Basic navigation & object manipulation
│   ├── render_all_floors.py    # Sample RGB/Depth/Seg/overview renderer (--scenes / --all)
│   ├── robot_demo.py           # Mobile manipulator robot (FPV + 3PV)
│   ├── robot_video.py          # Smooth physics-step MP4 video recording
│   ├── multi_agent_scenario.py   # 2-robot SMART-LLM / LaMMA-P scenario + MP4 output
│   └── convert_and_visualize.py  # End-to-end Unity YAML / Metadata JSON -> MJCF + FPV/3PV & state-change MP4 pipeline
├── tests/
│   └── test_controller.py        # 23 pytest tests covering 120 scenes, preconditions, multi-robot, FBX & importers
├── docs/
│   └── architecture.md       # This document
├── pyproject.toml
├── LICENSE
└── README.md
```

## 2. Execution Flow

```mermaid
flowchart LR
    User["User / RL Agent"] -->|"step(action, **kwargs)"| Ctrl["Controller"]
    Ctrl -->|"Update state / ctrl"| Sim["MuJoCo MjModel + MjData"]
    Sim -->|"mj_step() x N"| Sim
    Sim -->|"update_scene + render"| Ren["mujoco.Renderer (EGL)"]
    Ren -->|"RGB / Depth / Seg / 3PV"| Ev["Event"]
    Sim -->|"xpos / xquat / states"| Ev
    Ev -->|"Event(frame, metadata)"| User
```

Because MuJoCo runs directly in the Python process, each `step()` incurs zero network/pipe serialization overhead. For pure state/RL rollouts, setting `renderImage=False` skips offscreen rendering completely.

## 3. Coordinate System Mapping

AI2-THOR uses a **Y-up** convention while MuJoCo uses a **Z-up** convention:

| Axis / Angle | AI2-THOR (Y-up) | MuJoCo (Z-up) |
|---|---|---|
| Right | `+X` | `+X` |
| Up | `+Y` | `+Z` |
| Forward (yaw = 0) | `+Z` | `+Y` |
| Yaw (`rotation.y`) | Clockwise around `+Y` (deg) | Clockwise around `+Z` (rad) |
| Pitch (`cameraHorizon`) | `+` looks down (deg) | `-Z` component of forward vector |

Conversion helpers live in `mujoco_ai2thor/utils.py` (`ai2thor_to_mujoco_pos`, `mujoco_to_ai2thor_pos`, `camera_vectors_mujoco`, `camera_mat_mujoco`).

## 4. Scene & Asset Pipeline

- **`assets.py`**: Defines `AssetTemplate` entries for 75+ AI2-THOR object types (including derived `*Sliced` and `EggCracked` types) with `salientMaterials`, `pickupable`, `openable`, `toggleable`, `receptacle`, `sliceable`, `cookable`, `breakable`, `dirtyable`, `canFillWithLiquid`, `moveable`, and `mass`. `build_asset_geoms()` constructs multi-geom MJCF bodies (e.g., `Apple` with stem, `Mug` with handle, `Laptop` with screen, `Sofa`/`Bed`/`Chair` with backrests, `Lamp` with pole/shade).
- **`scenes.py`**:
  - Canonical layouts for `FloorPlan1` (Kitchen), `FloorPlan201` (Living Room), `FloorPlan301` (Bedroom), and `FloorPlan401` (Bathroom).
  - Deterministic seeded procedural generation for `FloorPlan2`–`30`, `202`–`230`, `302`–`330`, and `402`–`430` (120 total scenes), with every scene containing the full canonical iTHOR object set for its room category.
  - Generates `agent_count` color-coded mobile manipulator bodies (`robot_base`, `robot_base_1`, ...) for simultaneous multi-robot simulation.
  - Supports loading any external MuJoCo MJCF `.xml` path directly via `Controller(scene="path/to/model.xml")`.

## 5. Collision, Physics & AI2-THOR Preconditions

- **Agent Navigation**: `MoveAhead`, `MoveBack`, `MoveLeft`, `MoveRight`, and `Teleport`/`TeleportFull` sub-step along the movement vector and cast 8-direction horizontal rays (`mujoco.mj_ray`) at three heights (`0.25m`, `0.55m`, `0.85m`) against static/world geoms (excluding robot self-geoms in group `1`) and room bounds.
- **Object Dynamics**: Pickupable objects use MuJoCo `<freejoint/>`. When picked up, their pose is synced to the agent hand offset (or `robot_ee_site` / `robot_ee_site_i` in `agentMode="arm"`). On `PutObject`, `DropHandObject`, or `ThrowObject`, they are released into MuJoCo gravity and collision physics.
- **Articulated Joints & Containment**: `Fridge` and `Cabinet` doors use `hinge` joints; `Drawer` uses a `slide` joint. `OpenObject` / `CloseObject` actuate these joints across `open_range`. `PickupObject` and `PutObject` enforce that `openable` receptacles must be open (`isOpen=True`) unless `forceAction=True`.
- **Action Preconditions & Object Splitting** (overridable via `forceAction=True`):
  - `SliceObject`: Requires holding `Knife` or `ButterKnife`; hides the original body and dynamically recompiles the MJCF model (preserving all joint/mocap states) to spawn 2 physical `<freejoint/>` `<Type>Sliced` / `EggCracked` pieces.
  - `CookObject`: Requires an active (`isToggled=True`) `StoveBurner`, `Microwave`, or `Toaster` within `1.0m`.
  - `CleanObject`: Requires an active `Faucet`/`Sink` nearby or holding a `DishSponge`/`Cloth`.
  - `FillObjectWithLiquid`: Requires an active `Faucet`/`Sink` nearby.

## 6. Embodied Robots (`agentMode="arm"`)

In `agentMode="arm"`, the scene activates all `agentCount` mobile manipulators (`robot_base`, `robot_base_1`, ...):
- **Joints & Actuators**: Each robot has `arm_lift_joint` (slide Z), `arm_shoulder_joint` (hinge Z), `arm_elbow_joint` (hinge Z), `gripper_l_joint`, and `gripper_r_joint`, driven by MuJoCo `<position>` actuators (`data.ctrl`).
- **Control Actions**:
  - `SetRobotJoints(lift=..., shoulder=..., elbow=..., gripper=..., agentId=...)`: Direct joint-space position control for the specified robot.
  - `MoveArm(position={"x": ..., "y": ..., "z": ...}, agentId=...)`: Analytic 2-link planar inverse kinematics + lift height.
- **Third-Party Camera**: `AddThirdPartyCamera` positions `third_party_cam_body`, populating `event.third_party_camera_frames` with all `N` robots visible simultaneously.

## 7. Rendering & Video Recording

- **Offscreen Rendering**: Uses `mujoco.Renderer` with EGL (`MUJOCO_GL=egl` auto-set on headless Linux when `DISPLAY` is unset).
- **Outputs**: RGB (`event.frame`), metric depth (`event.depth_frame`), and per-object instance segmentation (`event.instance_segmentation_frame`, `event.instance_masks`, `event.instance_detections2D`).
- **Video Recording**: `controller.start_recording(physics_stride=N)` captures frames every `N` physics sub-steps during `mj_step()`, and `controller.stop_recording("out.mp4", view="both")` exports smooth H.264 MP4 videos via `imageio-ffmpeg`.

## 8. Multi-Agent, SMART-LLM & LaMMA-P Compatibility

`mujoco-ai2thor` is compatible with multi-robot task planning frameworks including **[SMART-LLM](https://github.com/SMARTlab-IU/SMART-LLM)** (`SMARTlab-IU/SMART-LLM`) and **[LaMMA-P](https://github.com/tasl-lab/LaMMA-P)** (`tasl-lab/LaMMA-P`):

- **Drop-in Import**: `from mujoco_ai2thor.controller import Controller` mirrors `from ai2thor.controller import Controller`.
- **Multi-Agent State (`agentCount`, `agentId`)**: `Controller(agentCount=N)` and `step("Initialize", agentCount=N)` maintain `N` independent `_AgentState` instances. Passing `agentId=i` to `controller.step(...)` routes the action to agent `i`, and `event.events` returns the list of `N` per-agent `Event` objects (`event.events[i].metadata`, `event.events[i].frame`).
- **Symbolic & PDDL Metadata**: Supports `TeleportFull`, `GetReachablePositions`, `AddThirdPartyCamera` (`event.third_party_camera_frames`), `axisAlignedBoundingBox` (`center`, `size`), dynamic `parentReceptacles` and `receptacleObjectIds` containment tracking (used for PDDL state/postcondition checks in LaMMA-P), and all object state actions (`PickupObject`, `PutObject`, `OpenObject`, `CloseObject`, `SliceObject`, `CookObject`, `BreakObject`, `DirtyObject`, `CleanObject`, `ToggleObjectOn`, `ToggleObjectOff`).
- **Scope Note**: The 120 `FloorPlan` scenes are procedural MuJoCo equivalents of iTHOR layouts rather than exact Unity mesh coordinates, so any hardcoded Unity coordinates in custom scripts should query `GetReachablePositions` or object `position` metadata dynamically (which SMART-LLM and LaMMA-P planners do).

## 9. Importing Unity YAML Scenes, FBX 3D Meshes & UV Textures (`unity_importer.py`, `fbx_mesh.py`)

`mujoco_ai2thor/unity_importer.py` and `mujoco_ai2thor/fbx_mesh.py` directly parse Unity text-serialized `.unity`/`.prefab`/`.meta` YAML files and Kaydara Binary `.fbx` models from `allenai/ai2thor` (`unity/Assets/`) without running Unity, `pyyaml`, or external 3D libraries:

- **Unity YAML Resolution**: Indexes `.meta` GUIDs to resolve `PrefabInstance` references, nested `Transform` parent-child hierarchies (`m_Father`, `m_TransformParent`), and root vs. child `m_IsActive` overrides.
- **FBX Architecture & Object Meshes (`fbx_mesh.py`)**:
  - Exports full room architecture (`Scenes/SourceFiles_physics/FloorPlan*_physics.fbx`) grouped by material with Unity's right-handed-to-left-handed X-axis flip `(-x, z, y)` and outward normal winding.
  - Exports 60+ object `.obj` meshes with FBX `LayerElementUV` (`vt` / `f v/vt`) coordinates, multi-submesh hierarchy merging (`_read_fbx_transformed_geoms`), and auto-discovered Albedo PNG texture caches (wood planks, marble countertops, white wall tiles, `Book` cover atlas crop, `Lettuce`, `Bread`, `Tomato`, `Apple`, `Potato`, etc.).
- **Physics, Containment & Visual State Animations**:
  - Automatically depenetrates initial `freejoint` contacts (`_depenetrate_mjcf`) while keeping items stored inside closed `Cabinet`/`Drawer`/`Fridge`/`Microwave` receptacles neatly enclosed.
  - Synthesizes articulated `hinge`/`slide` joints and visual FX geoms for `Fridge` (swinging door + translucent interior shelves revealing `Egg`), `Cabinet` (swinging door + translucent `mat_CabinetMat` revealing `WineBottle`/`Cup`/`Plate`), `Drawer` (sliding front), `Microwave` (swinging door + warm amber glow), `StoveKnob` (rotating knob + 12-jet blue/orange gas burner flame rings), and `Faucet` (nozzle-aligned water stream).
- Loadable directly via `Controller(scene=".../FloorPlan1_physics.unity")` or batch-exported and visualized via `examples/convert_and_visualize.py` (`fpv_walkthrough.mp4`, `walkthrough.mp4`, `state_changes.mp4`).

## 10. Importing Runtime `metadata` JSON (`metadata_importer.py`, Method 2) & Comparison

`mujoco_ai2thor/metadata_importer.py` converts dumped AI2-THOR `event.metadata` JSON files (`examples/convert_and_visualize.py --json-dir ...` or `Controller(scene=".../FloorPlan1.json")`) into MuJoCo MJCF XML, reusing the same `fbx_mesh.py` 3D mesh cache when `--assets-dir` is provided.

| Aspect | Method 1: Unity YAML (`unity_importer.py`) | Method 2: Metadata JSON (`metadata_importer.py`) |
|---|---|---|
| **Requires Unity / `ai2thor` binary?** | No (only `allenai/ai2thor` repo files) | Yes (to dump `event.metadata` once) |
| **ObjectId & Runtime Attributes** | Inferred from YAML (`objectID` / Prefab name) | 100% exact (`objectId`, `pickupable`, `openable`, `salientMaterials`, etc.) |
| **World Coordinates & AABB** | Resolved from `Transform` + `BoxCollider` + `_depenetrate_mjcf` | 100% exact post-startup Unity AABB + `_depenetrate_mjcf` |
| **Non-`SimObjPhysics` Structures (`Wall`, `DoorFrame`)** | Included from `.unity` scene | Only present if included in `objects` metadata |
| **Agent Start Position** | Auto-computed free floor spot | Exact `metadata["agent"]["position"]` |
