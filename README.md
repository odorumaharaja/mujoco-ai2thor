# mujoco-ai2thor

Self-contained AI2-THOR-compatible environment and demos powered by **MuJoCo** and **allenai/molmospaces** iTHOR assets (without requiring `pip install ai2thor` or Unity).

## Setup

```bash
uv sync
```

## Download Assets (`allenai/molmospaces`)

Download the iTHOR MJCF scenes and THOR object assets from Hugging Face (`allenai/molmospaces`):

```bash
uv run python download.py assets --data_source_dir mujoco/scenes/ithor/20251217 --no-versioned -y
uv run python download.py assets --data_source_dir mujoco/objects/thor/20251117 --no-versioned -y
```

## Usage

### 1. Run an iTHOR MJCF Scene Directly in MuJoCo

```bash
uv run python run_scene.py --list
uv run python run_scene.py FloorPlan1
uv run python run_scene.py FloorPlan1 --headless --steps 100
```

### 2. AI2-THOR-Compatible Controller Demo

```bash
uv run python demo_ai2thor.py --scene FloorPlan1
```

### 3. Visualization Demo (RGB + Depth + Top-Down Map + HUD)

```bash
# Headless dashboard frames + GIF (saved to demo_output/visual/)
uv run python demo_ai2thor_visual.py --scene FloorPlan1

# Interactive 3D MuJoCo viewer (requires GUI display)
uv run python demo_ai2thor_visual.py --scene FloorPlan1 --interactive
```

### 4. Python API (`mujoco_ai2thor`)

```python
from mujoco_ai2thor import Controller, CloudRendering

with Controller(
    platform=CloudRendering,
    scene="FloorPlan1",
    renderDepthImage=True,
    renderInstanceSegmentation=True,
) as controller:
    event = controller.step("MoveAhead")
    print(event.frame.shape, event.depth_frame.shape, len(event.instance_detections2D))
```

### 5. Run Tests

```bash
uv run python -m unittest discover -s tests -v
```

