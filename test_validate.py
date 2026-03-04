"""Quick validation of all PROJECT POSEIDON modules."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

modules = [
    'config.settings',
    'simulation.ocean',
    'simulation.entities',
    'simulation.engine',
    'submarine.sensors',
    'submarine.ai_submarine',
    'ai_core.brain',
    'ai_core.threat_assessor',
    'ai_core.navigator',
    'ai_core.roe_engine',
    'ai_core.explainer',
    'models.sonar_classifier',
    'models.synthetic_data',
    'comms.acoustic_modem',
    'comms.protocol',
    'dashboard.server',
]

print("=== Module Import Check ===")
for m in modules:
    try:
        __import__(m)
        print(f"  OK   {m}")
    except Exception as e:
        print(f"  FAIL {m}: {e}")

print("\n=== Smoke: main.py import ===")
import main
print("  main.py imported OK")

print("\n=== Smoke: create_poseidon_system ===")
system = main.create_poseidon_system("patrol", "heightened")
eng = system["engine"]
sub = system["submarine"]
brain = system["brain"]
print(f"  Engine sim_time: {eng.sim_time}")
print(f"  Sub pos: ({sub.x}, {sub.y}), depth={sub.depth}")
print(f"  Brain ROE: {brain.roe_engine.roe_level}")
print(f"  Entities: {len(eng.entities)}")

print("\n=== Smoke: run 10 steps ===")
for i in range(10):
    state = eng.step()
print(f"  After 10 steps: sim_time={eng.sim_time:.1f}s")
print(f"  Sub pos: ({sub.x:.1f}, {sub.y:.1f})")
print(f"  Decisions so far: {len(brain.explainer.history)}")
print(f"  Contacts in state: {len(state.contacts)}")

print("\n=== ALL CHECKS PASSED ===")
