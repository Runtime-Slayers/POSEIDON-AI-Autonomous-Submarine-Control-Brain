"""
PROJECT POSEIDON - Web Dashboard Server
=========================================
Real-time tactical display and AI decision visualization.
FastAPI + WebSocket for live updates during simulation.

Features:
- Real-time tactical map (ocean, submarine, contacts)
- AI decision panel with explainability
- Threat assessment display
- Communication status
- Sensor data visualization
- Mission timeline & event log
"""

import os
import json
import asyncio
import time
from typing import Dict, List, Set, Optional

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import HTMLResponse, FileResponse
    import uvicorn
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

from config.settings import DashboardConfig


app = FastAPI(title="PROJECT POSEIDON", 
              description="AI Submarine Command System Dashboard")

# WebSocket connections
active_connections: Set[WebSocket] = set()

# State buffer for dashboard
dashboard_state = {
    "simulation": {},
    "submarine": {},
    "contacts": [],
    "threats": [],
    "decisions": [],
    "communications": {},
    "sensor_data": {},
    "events": [],
    "mission_time": 0,
    "ai_status": {},
}


# --- Static files ---
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


if FASTAPI_AVAILABLE:
    @app.get("/", response_class=HTMLResponse)
    async def root():
        index_path = os.path.join(STATIC_DIR, "index.html")
        with open(index_path, 'r') as f:
            return f.read()

    @app.get("/health")
    async def health():
        return {"status": "operational", "system": "PROJECT POSEIDON",
                "connections": len(active_connections)}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        active_connections.add(websocket)
        try:
            # Send current state on connect
            await websocket.send_json({
                "type": "full_state",
                "data": dashboard_state,
            })
            # Keep connection alive and handle client messages
            while True:
                data = await websocket.receive_text()
                msg = json.loads(data)
                await handle_client_message(websocket, msg)
        except WebSocketDisconnect:
            active_connections.discard(websocket)
        except Exception:
            active_connections.discard(websocket)

    async def handle_client_message(ws: WebSocket, msg: Dict):
        """Handle commands from the dashboard client."""
        cmd = msg.get("command")
        if cmd == "get_state":
            await ws.send_json({"type": "full_state", "data": dashboard_state})
        elif cmd == "set_roe":
            # Allow changing ROE from dashboard
            dashboard_state["pending_roe_change"] = msg.get("level")
        elif cmd == "request_report":
            await ws.send_json({"type": "report", "data": dashboard_state.get("decisions", [])})


async def broadcast(message: Dict):
    """Broadcast a message to all connected WebSocket clients."""
    if not active_connections:
        return
    data = json.dumps(message)
    disconnected = set()
    for ws in active_connections:
        try:
            await ws.send_text(data)
        except Exception:
            disconnected.add(ws)
    active_connections -= disconnected


def update_state(key: str, value):
    """Update dashboard state and queue broadcast."""
    dashboard_state[key] = value


class DashboardBridge:
    """
    Bridge between simulation engine and web dashboard.
    Called by the simulation loop to push updates.
    """

    def __init__(self):
        self.event_log: List[Dict] = []
        self.decision_log: List[Dict] = []
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop

    def push_submarine_state(self, state: Dict):
        """Push submarine position, depth, speed, heading, battery, noise."""
        update_state("submarine", state)
        self._broadcast_async({"type": "submarine_update", "data": state})

    def push_contacts(self, contacts: List[Dict]):
        """Push sonar contact list."""
        update_state("contacts", contacts)
        self._broadcast_async({"type": "contacts_update", "data": contacts})

    def push_threats(self, threats: List[Dict]):
        """Push threat assessment results."""
        update_state("threats", threats)
        self._broadcast_async({"type": "threats_update", "data": threats})

    def push_decision(self, decision: Dict):
        """Push an AI decision with explanation."""
        self.decision_log.append(decision)
        # Keep last 50 decisions
        if len(self.decision_log) > 50:
            self.decision_log = self.decision_log[-50:]
        update_state("decisions", self.decision_log)
        self._broadcast_async({"type": "decision", "data": decision})

    def push_event(self, event: Dict):
        """Push a simulation event."""
        self.event_log.append(event)
        if len(self.event_log) > 100:
            self.event_log = self.event_log[-100:]
        update_state("events", self.event_log)
        self._broadcast_async({"type": "event", "data": event})

    def push_comms_status(self, status: Dict):
        """Push communication system status."""
        update_state("communications", status)
        self._broadcast_async({"type": "comms_update", "data": status})

    def push_sensor_data(self, data: Dict):
        """Push sensor visualization data (waterfall, bearing plot)."""
        update_state("sensor_data", data)
        self._broadcast_async({"type": "sensor_update", "data": data})

    def push_simulation_info(self, info: Dict):
        """Push simulation metadata (time, scenario, etc)."""
        update_state("simulation", info)
        update_state("mission_time", info.get("time", 0))
        self._broadcast_async({"type": "simulation_update", "data": info})

    def push_ai_status(self, status: Dict):
        """Push AI brain status (mode, confidence, ROE level)."""
        update_state("ai_status", status)
        self._broadcast_async({"type": "ai_status", "data": status})

    def _broadcast_async(self, msg: Dict):
        """Thread-safe broadcast."""
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(broadcast(msg), self.loop)


def start_dashboard(host: str = "0.0.0.0",
                     port: int = 8000):
    """Start the dashboard server (blocking)."""
    if not FASTAPI_AVAILABLE:
        print("[Dashboard] FastAPI not available. Install: pip install fastapi uvicorn")
        return

    # Mount static files
    if os.path.isdir(STATIC_DIR):
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    print(f"[Dashboard] Starting on http://localhost:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
