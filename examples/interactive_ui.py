"""Interactive Web UI for exploring and controlling FloorPlan1 (or any iTHOR / Unity scene).

Zero extra dependencies beyond `mujoco_ai2thor` and Python's standard library (`http.server`).
Works seamlessly in headless Linux, Wayland, WSL, and remote SSH environments via any web browser.

Usage:
  # Built-in FloorPlan1 (or auto-uses imported_mjcf_pipeline/FloorPlan1.xml if present):
  PYTHONPATH=. .venv/bin/python examples/interactive_ui.py

  # Directly load AI2-THOR Unity FloorPlan1 with FBX 3D meshes & UV textures:
  PYTHONPATH=. .venv/bin/python examples/interactive_ui.py --scene /tmp/ai2thor/unity/Assets/Scenes/FloorPlan1_physics.unity --assets-dir /tmp/ai2thor/unity/Assets

  # Any built-in iTHOR FloorPlan (1-30, 201-230, 301-330, 401-430):
  PYTHONPATH=. .venv/bin/python examples/interactive_ui.py --scene FloorPlan201 --port 8080
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
from pathlib import Path
import threading
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from mujoco_ai2thor import Controller


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>mujoco-ai2thor Interactive Viewer</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #181c25;
    --border: #2a3142;
    --text: #e6ebf5;
    --muted: #8b95ab;
    --accent: #4c8bf5;
    --ok: #34c759;
    --warn: #ff9f0a;
    --err: #ff453a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text);
    display: grid; grid-template-columns: 1fr 370px; height: 100vh; overflow: hidden;
  }
  .main { display: flex; flex-direction: column; padding: 12px; gap: 10px; overflow-y: auto; }
  .topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 8px 14px;
  }
  .topbar h1 { margin: 0; font-size: 16px; font-weight: 600; }
  .badge { font-size: 12px; padding: 3px 8px; border-radius: 999px; background: #232a3a; color: var(--muted); }
  .badge.ok { background: rgba(52,199,89,0.16); color: var(--ok); }
  .badge.err { background: rgba(255,69,58,0.16); color: var(--err); }
  .views { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px; display: flex; flex-direction: column; gap: 8px;
  }
  .card-hdr { display: flex; align-items: center; justify-content: space-between; font-size: 13px; font-weight: 600; }
  .viewport {
    width: 100%; aspect-ratio: 4/3; background: #000; border-radius: 6px;
    object-fit: contain; display: block;
  }
  .controls-grid { display: grid; grid-template-columns: auto 1fr; gap: 12px; align-items: start; }
  .dpad { display: grid; grid-template-columns: repeat(3, 48px); gap: 6px; }
  button {
    background: #242b3b; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 10px; font-size: 12px; cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #2f384d; border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.on { background: rgba(255,159,10,0.22); border-color: var(--warn); color: #ffd08a; }
  button.open { background: rgba(52,199,89,0.22); border-color: var(--ok); color: #a7f3bd; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .sliders { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 11px; color: var(--muted); }
  .sliders label { display: flex; flex-direction: column; gap: 3px; }
  .sidebar {
    background: var(--panel); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  .side-hdr { padding: 12px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }
  .search {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 10px; font-size: 13px;
  }
  .obj-list { flex: 1; overflow-y: auto; padding: 8px 12px; display: flex; flex-direction: column; gap: 6px; }
  .obj-item {
    background: #12161f; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .obj-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 12px; }
  .obj-name { font-weight: 600; }
  .obj-meta { font-size: 11px; color: var(--muted); }
  .status-bar { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; gap: 10px; }
  select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 8px; font-size: 12px;
  }
</style>
</head>
<body>
  <div class="main">
    <div class="topbar">
      <div class="row">
        <h1>mujoco-ai2thor Interactive UI</h1>
        <span id="sceneBadge" class="badge">Loading...</span>
      </div>
      <div class="row">
        <span id="actionBadge" class="badge">Ready</span>
        <button onclick="sendAction('Reset')">Reset (R)</button>
      </div>
    </div>

    <div class="views">
      <div class="card">
        <div class="card-hdr">
          <span>First-Person View (Robot)</span>
          <select id="fpvMode" onchange="refreshImages()">
            <option value="fpv">RGB</option>
            <option value="depth">Depth</option>
            <option value="seg">Segmentation</option>
          </select>
        </div>
        <img id="imgFpv" class="viewport" alt="FPV" />
      </div>
      <div class="card">
        <div class="card-hdr">
          <span>Third-Person Observer (3PV)</span>
          <span id="camInfo" class="obj-meta">Orbit camera</span>
        </div>
        <img id="img3pv" class="viewport" alt="3PV" />
        <div class="sliders">
          <label>Azimuth <input id="camAz" type="range" min="0" max="355" value="320" oninput="updateCam()" /></label>
          <label>Height <input id="camH" type="range" min="1.2" max="3.2" step="0.1" value="2.2" oninput="updateCam()" /></label>
          <label>Radius <input id="camR" type="range" min="1.4" max="3.8" step="0.1" value="2.6" oninput="updateCam()" /></label>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="controls-grid">
        <div>
          <div class="dpad">
            <button onclick="sendAction('RotateLeft', {degrees: 15})" title="Q / Left">↺ Q</button>
            <button class="primary" onclick="sendAction('MoveAhead', {moveMagnitude: 0.25})" title="W">↑ W</button>
            <button onclick="sendAction('RotateRight', {degrees: 15})" title="E / Right">↻ E</button>
            <button onclick="sendAction('MoveLeft', {moveMagnitude: 0.25})" title="A">← A</button>
            <button onclick="sendAction('MoveBack', {moveMagnitude: 0.25})" title="S">↓ S</button>
            <button onclick="sendAction('MoveRight', {moveMagnitude: 0.25})" title="D">→ D</button>
          </div>
        </div>
        <div style="display:flex; flex-direction:column; gap:8px;">
          <div class="row">
            <button onclick="sendAction('LookUp', {degrees: 10})">Look Up (↑)</button>
            <button onclick="sendAction('LookDown', {degrees: 10})">Look Down (↓)</button>
            <button onclick="toggleCrouch()">Crouch / Stand (C)</button>
            <button onclick="sendAction('DropHandObject')">Drop Held</button>
          </div>
          <div class="row">
            <strong style="font-size:12px;color:var(--muted);">Quick State Demos:</strong>
            <button onclick="quickToggleOpen('Fridge')">Fridge Open/Close</button>
            <button onclick="quickToggleOpen('Microwave')">Microwave Open/Close</button>
            <button onclick="quickTogglePower('Microwave')">Microwave ON/OFF</button>
            <button onclick="quickToggleOpen('Cabinet')">Cabinet Open/Close</button>
            <button onclick="quickTogglePower('StoveKnob', true)">Stove All ON/OFF</button>
            <button onclick="quickTogglePower('Faucet')">Faucet ON/OFF</button>
          </div>
          <div id="statusBar" class="status-bar"></div>
        </div>
      </div>
    </div>
  </div>

  <div class="sidebar">
    <div class="side-hdr">
      <div class="card-hdr">
        <span>Scene Objects (<span id="objCount">0</span>)</span>
        <select id="objFilter" onchange="renderObjects()">
          <option value="interactive">Interactive</option>
          <option value="all">All Objects</option>
          <option value="openable">Openable</option>
          <option value="toggleable">Toggleable</option>
          <option value="pickupable">Pickupable</option>
        </select>
      </div>
      <input id="objSearch" class="search" placeholder="Filter by type or ID (e.g. Fridge, Egg, Stove)..." oninput="renderObjects()" />
    </div>
    <div id="objList" class="obj-list"></div>
  </div>

<script>
let currentState = null;
let frameSeq = 0;
let camTimer = null;

function refreshImages() {
  frameSeq += 1;
  const mode = document.getElementById('fpvMode').value;
  document.getElementById('imgFpv').src = `/api/frame?view=${mode}&t=${frameSeq}`;
  document.getElementById('img3pv').src = `/api/frame?view=3pv&t=${frameSeq}`;
}

async function fetchState() {
  const res = await fetch('/api/state');
  currentState = await res.json();
  updateUI();
  refreshImages();
}

async function sendAction(action, params = {}) {
  const res = await fetch('/api/action', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action, params}),
  });
  currentState = await res.json();
  updateUI();
  refreshImages();
}

function toggleCrouch() {
  const standing = currentState?.agent?.isStanding ?? true;
  sendAction(standing ? 'Crouch' : 'Stand');
}

function updateCam() {
  clearTimeout(camTimer);
  camTimer = setTimeout(() => {
    const az = parseFloat(document.getElementById('camAz').value);
    const h = parseFloat(document.getElementById('camH').value);
    const r = parseFloat(document.getElementById('camR').value);
    const rad = az * Math.PI / 180.0;
    const x = r * Math.sin(rad);
    const z = r * Math.cos(rad);
    const yaw = (az + 180.0) % 360.0;
    document.getElementById('camInfo').textContent = `az=${az}° h=${h.toFixed(1)}m r=${r.toFixed(1)}m`;
    sendAction('AddThirdPartyCamera', {
      position: {x, y: h, z},
      rotation: {x: 26.0, y: yaw, z: 0.0},
      fieldOfView: 72.0,
    });
  }, 80);
}

function quickToggleOpen(otype) {
  if (!currentState) return;
  let obj = currentState.objects.find(o => o.objectType === otype && (otype !== 'Cabinet' || (o.position.z < -2.0 && o.position.y > 1.5 && o.position.x < -0.5)));
  if (!obj) obj = currentState.objects.find(o => o.objectType === otype);
  if (!obj) return;
  sendAction(obj.isOpen ? 'CloseObject' : 'OpenObject', {objectId: obj.objectId, forceAction: true});
}

async function quickTogglePower(otype, allOfType = false) {
  if (!currentState) return;
  const targets = currentState.objects.filter(o => o.objectType === otype);
  if (!targets.length) return;
  const anyOn = targets.some(o => o.isToggled);
  const act = anyOn ? 'ToggleObjectOff' : 'ToggleObjectOn';
  const list = allOfType ? targets : [targets[0]];
  for (const obj of list) {
    await sendAction(act, {objectId: obj.objectId, forceAction: true});
  }
}

function updateUI() {
  if (!currentState) return;
  document.getElementById('sceneBadge').textContent = currentState.sceneName;
  const ab = document.getElementById('actionBadge');
  ab.textContent = `${currentState.lastAction} (${currentState.lastActionSuccess ? 'OK' : 'FAIL'})`;
  ab.className = 'badge ' + (currentState.lastActionSuccess ? 'ok' : 'err');
  const a = currentState.agent;
  const p = a.position;
  document.getElementById('statusBar').innerHTML =
    `<span>Agent: (${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)}) | Yaw: ${a.rotation.y.toFixed(0)}° | Horizon: ${a.cameraHorizon.toFixed(0)}°</span>` +
    `<span>Held: ${currentState.heldObjectId || 'None'}</span>`;
  renderObjects();
}

function renderObjects() {
  if (!currentState) return;
  const q = document.getElementById('objSearch').value.trim().toLowerCase();
  const f = document.getElementById('objFilter').value;
  const list = currentState.objects.filter(o => {
    if (q && !o.objectType.toLowerCase().includes(q) && !o.objectId.toLowerCase().includes(q)) return false;
    if (f === 'openable') return o.openable;
    if (f === 'toggleable') return o.toggleable;
    if (f === 'pickupable') return o.pickupable;
    if (f === 'interactive') return o.openable || o.toggleable || o.pickupable;
    return true;
  });
  document.getElementById('objCount').textContent = list.length;
  const el = document.getElementById('objList');
  el.innerHTML = '';
  for (const o of list) {
    const item = document.createElement('div');
    item.className = 'obj-item';
    const badges = [];
    if (o.isOpen) badges.push('<span class="badge ok">Open</span>');
    if (o.isToggled) badges.push('<span class="badge" style="color:#ffd08a">ON</span>');
    if (o.isPickedUp) badges.push('<span class="badge ok">Held</span>');
    const btns = [];
    if (o.openable) {
      btns.push(`<button class="${o.isOpen ? 'open' : ''}" onclick="sendAction('${o.isOpen ? 'CloseObject' : 'OpenObject'}', {objectId:'${o.objectId}', forceAction:true})">${o.isOpen ? 'Close' : 'Open'}</button>`);
    }
    if (o.toggleable) {
      btns.push(`<button class="${o.isToggled ? 'on' : ''}" onclick="sendAction('${o.isToggled ? 'ToggleObjectOff' : 'ToggleObjectOn'}', {objectId:'${o.objectId}', forceAction:true})">${o.isToggled ? 'Turn OFF' : 'Turn ON'}</button>`);
    }
    if (o.pickupable && !o.isPickedUp) {
      btns.push(`<button onclick="sendAction('PickupObject', {objectId:'${o.objectId}', forceAction:true})">Pickup</button>`);
    }
    if (o.sliceable && !o.isSliced) {
      btns.push(`<button onclick="sendAction('SliceObject', {objectId:'${o.objectId}', forceAction:true})">Slice</button>`);
    }
    item.innerHTML = `
      <div class="obj-top">
        <span class="obj-name">${o.objectType}</span>
        <div class="row">${badges.join('')}</div>
      </div>
      <div class="obj-meta">${o.objectId} | d=${o.distance.toFixed(2)}m</div>
      <div class="row">${btns.join('')}</div>
    `;
    el.appendChild(item);
  }
}

window.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
  const k = e.key.toLowerCase();
  if (k === 'w') sendAction('MoveAhead', {moveMagnitude: 0.25});
  else if (k === 's') sendAction('MoveBack', {moveMagnitude: 0.25});
  else if (k === 'a') sendAction('MoveLeft', {moveMagnitude: 0.25});
  else if (k === 'd') sendAction('MoveRight', {moveMagnitude: 0.25});
  else if (k === 'q' || e.key === 'ArrowLeft') sendAction('RotateLeft', {degrees: 15});
  else if (k === 'e' || e.key === 'ArrowRight') sendAction('RotateRight', {degrees: 15});
  else if (e.key === 'ArrowUp') sendAction('LookUp', {degrees: 10});
  else if (e.key === 'ArrowDown') sendAction('LookDown', {degrees: 10});
  else if (k === 'c') toggleCrouch();
  else if (k === 'r') sendAction('Reset');
});

fetchState();
</script>
</body>
</html>
"""


class InteractiveSession:
    """Thread-safe wrapper around a `Controller` for the HTTP interactive viewer."""

    def __init__(self, scene: str, width: int = 640, height: int = 480) -> None:
        self.lock = threading.Lock()
        self.scene = scene
        self.controller = Controller(
            scene=scene,
            agentMode="arm",
            width=width,
            height=height,
            renderDepthImage=True,
            renderInstanceSegmentation=True,
            physicsStepCount=4,
        )
        self._init_default_3pv()

    def _init_default_3pv(self) -> None:
        az_rad = math.radians(320.0)
        self.controller.step(
            "AddThirdPartyCamera",
            position={"x": 2.6 * math.sin(az_rad), "y": 2.2, "z": 2.6 * math.cos(az_rad)},
            rotation={"x": 26.0, "y": 140.0, "z": 0.0},
            fieldOfView=72.0,
        )

    def get_state_json(self) -> Dict[str, Any]:
        with self.lock:
            ev = self.controller.last_event
            md = ev.metadata
            held = next((o["objectId"] for o in md["objects"] if o.get("isPickedUp")), None)
            return {
                "sceneName": md.get("sceneName", self.scene),
                "agent": md.get("agent", {}),
                "lastAction": md.get("lastAction", ""),
                "lastActionSuccess": md.get("lastActionSuccess", True),
                "errorMessage": md.get("errorMessage", ""),
                "heldObjectId": held,
                "objects": md.get("objects", []),
            }

    def step_action(self, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if action == "Reset":
                self.controller.reset(self.scene)
                self._init_default_3pv()
            else:
                self.controller.step(action, **params)
        return self.get_state_json()

    def get_frame_jpeg(self, view: str = "fpv") -> bytes:
        with self.lock:
            ev = self.controller.last_event
            img_arr: Optional[np.ndarray] = None
            if view == "3pv" and ev.third_party_camera_frames:
                img_arr = ev.third_party_camera_frames[0]
            elif view == "depth" and ev.depth_frame is not None:
                d = ((1.0 - np.clip(ev.depth_frame, 0.0, 6.0) / 6.0) * 255.0).astype(np.uint8)
                img_arr = np.stack([d] * 3, axis=-1)
            elif view == "seg" and ev.instance_segmentation_frame is not None:
                img_arr = ev.instance_segmentation_frame
            else:
                img_arr = ev.frame
            if img_arr is None:
                img_arr = np.zeros((480, 640, 3), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img_arr).save(buf, format="JPEG", quality=88)
            return buf.getvalue()

    def close(self) -> None:
        with self.lock:
            self.controller.stop()


def _make_handler(session: InteractiveSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep terminal output clean

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", _HTML_PAGE.encode("utf-8"))
            elif parsed.path == "/api/state":
                payload = json.dumps(session.get_state_json()).encode("utf-8")
                self._send(200, "application/json", payload)
            elif parsed.path == "/api/frame":
                qs = parse_qs(parsed.query)
                view = qs.get("view", ["fpv"])[0]
                self._send(200, "image/jpeg", session.get_frame_jpeg(view))
            else:
                self._send(404, "text/plain", b"Not Found")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/action":
                self._send(404, "text/plain", b"Not Found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            action = str(req.get("action", "Pass"))
            params = dict(req.get("params", {}) or {})
            payload = json.dumps(session.step_action(action, params)).encode("utf-8")
            self._send(200, "application/json", payload)

    return Handler


def _resolve_scene_arg(scene_arg: Optional[str], assets_dir: Optional[Path]) -> str:
    if scene_arg:
        return scene_arg
    # Default: load AI2-THOR Unity FloorPlan1 directly (preserves all FBX meshes, UV textures & articulated joints)
    if assets_dir is not None:
        unity_fp1 = assets_dir / "Scenes" / "FloorPlan1_physics.unity"
        if unity_fp1.exists():
            return str(unity_fp1)
    return "FloorPlan1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Web UI for exploring mujoco-ai2thor scenes.")
    parser.add_argument("--scene", type=str, default=None, help="Scene name (e.g. FloorPlan1), .xml, or .unity path.")
    parser.add_argument("--assets-dir", type=Path, default=Path("/tmp/ai2thor/unity/Assets"), help="AI2-THOR unity/Assets directory (used when --scene is a .unity file).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    scene_path = _resolve_scene_arg(args.scene, args.assets_dir)
    print(f"Loading scene: {scene_path}")
    session = InteractiveSession(scene=scene_path, width=args.width, height=args.height)
    server = HTTPServer((args.host, args.port), _make_handler(session))
    print(f"Interactive UI running at http://{args.host}:{args.port}  (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
        session.close()


if __name__ == "__main__":
    main()
