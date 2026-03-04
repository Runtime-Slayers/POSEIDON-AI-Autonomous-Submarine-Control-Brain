"""
PROJECT POSEIDON - Main System Runner
=======================================
Integrates all subsystems and runs the full AI submarine
simulation with real-time dashboard visualization.

Usage:
    python main.py                  # Run default patrol scenario
    python main.py --scenario high  # Run high-threat scenario
    python main.py --demo           # Run summit demo mode
    python main.py --dashboard-only # Launch dashboard without sim
"""

import os
import sys
import time
import json
import signal
import asyncio
import argparse
import threading
from typing import Optional

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import (
    SIM, SUBMARINE, AI, COMM, DASHBOARD,
    ROELevel, MissionType, SubmarineState, ThreatLevel, CommMode,
)
from simulation.ocean import OceanEnvironment
from simulation.entities import ScenarioBuilder
from simulation.engine import SimulationEngine
from submarine.ai_submarine import AISubmarine
from submarine.sensors import SensorSuite
from submarine.multi_sensor_fusion import MultiSensorFusionEngine
from submarine.stealth_manager import StealthManager
from ai_core.brain import AIBrain
from comms.acoustic_modem import AcousticModem, AcousticChannel
from comms.protocol import CommunicationManager
from models.sonar_classifier import SonarClassifier
from models.decision_transformer import DecisionEngine


def create_poseidon_system(scenario: str = "patrol",
                            roe_level: str = "heightened",
                            weights_path: str = None):
    """
    Initialize the complete PROJECT POSEIDON system.
    Returns all components ready to run.
    """
    print("=" * 60)
    print("  PROJECT POSEIDON - AI Submarine Command System")
    print("  Autonomous Underwater Decision Engine v1.0")
    print("=" * 60)
    print()

    # 1. Simulation Engine (creates ocean + loads scenario entities)
    print(f"[1/7] Building simulation engine (scenario: {scenario})...")
    engine = SimulationEngine(scenario=scenario, seed=42)
    ocean = engine.ocean
    world_km = SIM.world_width / 1000.0
    print(f"       World: {world_km:.0f}km x {world_km:.0f}km")
    print(f"       Max depth: {ocean.bathymetry.min():.0f}m")
    print(f"       Entities spawned: {len(engine.entities)}")

    # 2. AI Submarine
    print("[2/7] Initializing AI submarine platform...")
    center = SIM.world_width / 2.0
    sub = AISubmarine(
        name="POSEIDON-1",
        start_x=center,
        start_y=center,
        start_depth=150.0,
        specs=SUBMARINE,
    )
    engine.ai_submarine = sub
    print(f"       Position: ({sub.x:.1f}, {sub.y:.1f}) Depth: {sub.depth}m")

    # 3. Sonar Classifier
    print("[3/7] Loading sonar classifier...")
    wpath = weights_path or "models/weights/sonar_cnn.pth"
    classifier = SonarClassifier(wpath)
    mode = "ML" if classifier.use_ml else "Heuristic"
    print(f"       Mode: {mode}")

    # 4. AI Brain
    print("[4/7] Initializing AI brain...")
    roe_map = {
        "peacetime": ROELevel.PEACETIME,
        "heightened": ROELevel.HEIGHTENED,
        "defensive": ROELevel.WARTIME_DEFENSIVE,
        "offensive": ROELevel.WARTIME_OFFENSIVE,
    }
    initial_roe = roe_map.get(roe_level, ROELevel.HEIGHTENED)

    brain = AIBrain(roe_level=initial_roe)
    brain.sonar_classifier = classifier
    engine.ai_brain = brain
    print(f"       ROE Level: {initial_roe.value}")

    # 5. Multi-Sensor Fusion Engine (10-domain)
    print("[5/10] Initializing multi-sensor fusion engine...")
    fusion = MultiSensorFusionEngine()
    print(f"        Sensors: {len(fusion.sensors)} domains active")

    # 6. Stealth Manager (9-domain + counter-detection)
    print("[6/10] Initializing stealth management system...")
    stealth = StealthManager()
    print(f"        Domains: 9 stealth dimensions")

    # 7. Decision Transformer (8M-param tactical AI)
    print("[7/10] Loading Decision Transformer...")
    dt_weights = "checkpoints/best_model.pt"
    decision_engine = DecisionEngine(
        model_path=dt_weights if os.path.exists(dt_weights) else None,
        context_len=20,
        desired_return=1.0,
    )
    print(f"        Context length: 20 timesteps")

    # 8. Communication System
    print("[8/10] Initializing communication protocol...")
    comms = CommunicationManager()
    modem = AcousticModem()
    channel = AcousticChannel(range_km=15, depth_m=200, sea_state=3)
    print(f"        Channel condition: {channel.condition.value}")

    # 9. Summary
    print(f"[9/10] Time step: {SIM.time_step}s | "
          f"Duration: {SIM.max_simulation_time / 3600:.0f}h")

    # 10. Ready
    print("[10/10] All systems operational.")
    print()

    return {
        "engine": engine,
        "ocean": ocean,
        "submarine": sub,
        "classifier": classifier,
        "brain": brain,
        "fusion": fusion,
        "stealth": stealth,
        "decision_engine": decision_engine,
        "comms": comms,
        "modem": modem,
        "channel": channel,
    }


def run_simulation(system: dict, max_steps: int = None,
                    speed_multiplier: float = 1.0,
                    dashboard_bridge=None,
                    verbose: bool = True):
    """
    Run the simulation loop.

    The SimulationEngine.step() already calls brain.think() internally
    and returns a SimulationState with ai_decisions and contacts.
    We layer communication and dashboard push on top.
    """
    engine = system["engine"]
    brain = system["brain"]
    comms = system["comms"]
    modem = system["modem"]
    channel = system["channel"]
    sub = system["submarine"]

    max_steps = max_steps or int(SIM.max_simulation_time / SIM.time_step)

    print(f"\n{'='*60}")
    print(f"  SIMULATION STARTED")
    print(f"  Max steps: {max_steps} | Time step: {SIM.time_step}s")
    print(f"{'='*60}\n")

    start_time = time.time()
    step_count = 0

    try:
        for step in range(max_steps):
            step_count = step + 1

            # 1. Advance simulation (updates entities, sub, and runs AI brain)
            state = engine.step()
            sim_time = engine.sim_time
            decisions = state.ai_decisions
            contacts = state.contacts

            # 2. Communication cycle (every 60 simulated seconds)
            comm_interval = max(1, int(60 / SIM.time_step))
            if step % comm_interval == 0:
                # Queue periodic position report
                comms.queue_position_report(
                    sub.x / 111000.0 + 35.0,   # Rough lat from meters
                    sub.y / 111000.0 - 72.0,    # Rough lon from meters
                    sub.depth, sub.speed, sub.heading,
                    priority=3,
                )

                # Determine threat level for comms scheduler
                highest = brain.threat_assessor.get_highest_threat()
                threat_level = (highest.threat_level
                                if highest else ThreatLevel.NONE)

                contacts_for_comms = [
                    {"range_km": c.get("range_estimate", 50000) / 1000}
                    for c in contacts
                ]
                comms.attempt_transmission(
                    sim_time, threat_level,
                    contacts_for_comms, 55.0,
                    modem, channel,
                )

            # 3. Push to dashboard
            if dashboard_bridge:
                _push_dashboard(dashboard_bridge, sub, contacts,
                                decisions, comms, engine, sim_time,
                                step, speed_multiplier)

            # 4. Verbose console output (every ~300 sim-seconds)
            verbose_interval = max(1, int(300 / SIM.time_step))
            if verbose and step % verbose_interval == 0:
                n_contacts = len(contacts)
                print(f"[{format_mission_time(sim_time)}] "
                      f"Pos:({sub.x:.0f},{sub.y:.0f}) "
                      f"D:{sub.depth:.0f}m S:{sub.speed:.1f}kt "
                      f"H:{sub.heading:.0f}\u00b0 "
                      f"Noise:{sub.get_noise_level():.0f}dB "
                      f"Contacts:{n_contacts} "
                      f"Battery:{sub.get_battery_percent():.0f}%")

            # 5. Sim speed control
            if speed_multiplier < 100:
                time.sleep(SIM.time_step / max(speed_multiplier, 0.1))

    except KeyboardInterrupt:
        print("\n\n[SIMULATION INTERRUPTED BY OPERATOR]")

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  SIMULATION COMPLETE")
    print(f"  Steps: {step_count} | "
          f"Sim time: {format_mission_time(engine.sim_time)}")
    print(f"  Real time: {elapsed:.1f}s")
    print(f"  Decisions made: {len(brain.explainer.history)}")
    print(f"{'='*60}")

    # Generate mission report
    report = brain.explainer.generate_mission_report()
    print("\n" + report)

    return brain.explainer.history


def _push_dashboard(bridge, sub, contacts, decisions, comms,
                    engine, sim_time, step, speed_multiplier):
    """Push all state to the web dashboard bridge."""
    # Submarine state
    bridge.push_submarine_state({
        "lat": sub.x / 111000.0 + 35.0,
        "lon": sub.y / 111000.0 - 72.0,
        "depth": sub.depth,
        "speed": sub.speed,
        "heading": sub.heading,
        "battery": sub.get_battery_percent(),
        "noise_db": sub.get_noise_level(),
        "state": sub.state.value if hasattr(sub.state, 'value') else str(sub.state),
    })

    # Contacts
    contact_list = []
    for c in contacts:
        contact_list.append({
            "id": c.get("contact_id", "?"),
            "type": c.get("classification", "unknown"),
            "name": c.get("contact_id", "?"),
            "bearing": c.get("bearing", 0),
            "range_km": c.get("range_estimate", 0) / 1000,
            "snr": c.get("snr", 0),
            "threat": "UNKNOWN",
            "confidence": c.get("confidence", 0),
        })
    bridge.push_contacts(contact_list)

    # AI decisions
    for d in decisions:
        bridge.push_decision({
            "level": d.get("level", "tactical"),
            "action": d.get("action", ""),
            "reasoning": d.get("reasoning", ""),
            "confidence": d.get("confidence", 0),
            "time": format_mission_time(sim_time),
        })

    # Simulation info
    bridge.push_simulation_info({
        "time": sim_time,
        "step": step,
        "speed_multiplier": speed_multiplier,
        "entities": len(engine.entities),
    })

    # Comms status
    comm_status = comms.get_comm_status()
    bridge.push_comms_status({
        "mode": "BURST" if comm_status["total_sent"] > 0 else "SILENT",
        "queued": comm_status["queued_messages"],
        "sent": comm_status["total_sent"],
        "detection_risk": 0.12,
        "last_tx": format_mission_time(sim_time),
        "bandwidth": "1200 bps",
    })


def format_mission_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"T+{h:02d}:{m:02d}:{s:02d}"


def run_with_dashboard(system: dict, speed_multiplier: float = 10.0):
    """Run simulation with live web dashboard."""
    try:
        from dashboard.server import DashboardBridge, start_dashboard, app
        import uvicorn
    except ImportError:
        print("[ERROR] Dashboard dependencies not installed.")
        print("Run: pip install fastapi uvicorn")
        return

    bridge = DashboardBridge()

    # Start dashboard in background thread
    def run_server():
        uvicorn.run(app, host="0.0.0.0", port=8000,
                    log_level="warning")

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

    print(f"\n[Dashboard] Open http://localhost:8000 in your browser\n")
    time.sleep(1)  # Let server start

    # Get event loop for bridge
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    bridge.set_loop(loop)

    # Run simulation
    run_simulation(system, speed_multiplier=speed_multiplier,
                   dashboard_bridge=bridge, verbose=True)


def main():
    parser = argparse.ArgumentParser(
        description="PROJECT POSEIDON - AI Submarine Command System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Scenarios:
  patrol        Standard patrol mission (default)
  high_threat   Dense hostile environment
  stealth       Stealth infiltration mission

ROE Levels:
  peacetime     No weapons engagement permitted
  heightened    Self-defense only (default)
  defensive     Active defense authorized
  offensive     Full engagement authorized

Examples:
  python main.py
  python main.py --scenario high_threat --roe defensive
  python main.py --demo --speed 50
  python main.py --dashboard-only
        """)

    parser.add_argument('--scenario', '-s',
                        choices=['patrol', 'high_threat', 'stealth'],
                        default='patrol',
                        help='Mission scenario')
    parser.add_argument('--roe', '-r',
                        choices=['peacetime', 'heightened', 'defensive', 'offensive'],
                        default='heightened',
                        help='Rules of engagement level')
    parser.add_argument('--speed', type=float, default=10.0,
                        help='Simulation speed multiplier')
    parser.add_argument('--steps', type=int, default=None,
                        help='Maximum simulation steps')
    parser.add_argument('--dashboard', '-d', action='store_true',
                        help='Enable web dashboard')
    parser.add_argument('--dashboard-only', action='store_true',
                        help='Launch dashboard without simulation')
    parser.add_argument('--demo', action='store_true',
                        help='Summit demo mode (dashboard + curated scenario)')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to sonar classifier weights')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Minimal console output')

    args = parser.parse_args()

    if args.dashboard_only:
        print("Starting dashboard server only...")
        from dashboard.server import start_dashboard
        start_dashboard()
        return

    if args.demo:
        args.scenario = 'high_threat'
        args.roe = 'heightened'
        args.dashboard = True
        args.speed = 20.0

    # Initialize system
    system = create_poseidon_system(
        scenario=args.scenario,
        roe_level=args.roe,
        weights_path=args.weights,
    )

    if args.dashboard:
        run_with_dashboard(system, speed_multiplier=args.speed)
    else:
        run_simulation(
            system,
            max_steps=args.steps,
            speed_multiplier=args.speed,
            verbose=not args.quiet,
        )


if __name__ == "__main__":
    main()
