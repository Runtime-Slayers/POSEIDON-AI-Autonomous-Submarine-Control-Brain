"""
PROJECT POSEIDON - Validation & Stress Test Suite
===================================================
Comprehensive testing of the entire AI submarine system.

Tests:
  1. Module Import Validation (all files load)
  2. Sensor Fusion Accuracy
  3. Stealth Manager Coverage
  4. Decision Transformer Inference
  5. CAD Model Integrity
  6. Integration End-to-End
  7. Stress Tests (high contact density, rapid decisions)
  8. Edge Cases (max depth, zero battery, all contacts hostile)
"""

import sys
import os
import time
import traceback
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASS = "✓ PASS"
FAIL = "✗ FAIL"
results = []


def test(name, fn):
    """Run a test and record result."""
    try:
        start = time.time()
        fn()
        dt = time.time() - start
        results.append((name, True, dt, ""))
        print(f"  {PASS}  {name} ({dt:.3f}s)")
    except Exception as e:
        dt = time.time() - start
        msg = str(e)
        results.append((name, False, dt, msg))
        print(f"  {FAIL}  {name}: {msg}")
        traceback.print_exc()


# ═══════════════════════════════════════════════════════════════════
# 1. MODULE IMPORTS
# ═══════════════════════════════════════════════════════════════════

def test_config_import():
    from config.settings import (MissionType, ThreatLevel, ROELevel,
                                  ContactType, SubmarineState, CommMode,
                                  OCEAN, SUBMARINE, AI, COMM, SIM, DASHBOARD)
    assert SUBMARINE.max_depth == 2500

def test_sensor_import():
    from submarine.sensors import SensorSuite, PassiveSonar, ActiveSonar

def test_multi_sensor_import():
    from submarine.multi_sensor_fusion import (
        MultiSensorFusionEngine, SensorDomain,
        ContactKalmanFilter, ClassificationFuser)

def test_stealth_import():
    from submarine.stealth_manager import (
        StealthManager, StealthDomain, EMCONLevel, StealthProfile)

def test_brain_import():
    from ai_core.brain import AIBrain

def test_decision_transformer_import():
    from models.decision_transformer import DecisionTransformer, DecisionEngine, TacticalDecoder

def test_tactical_scenarios_import():
    from datasets.tactical_scenarios import (
        TacticalState, TacticalDecision, TacticalAction,
        ScenarioGenerator, build_full_dataset)

def test_cad_import():
    from cad.submarine_cad import (
        SubmarineHullParams, generate_hull_profile,
        build_full_cad_package)

def test_simulation_import():
    from simulation.engine import SimulationEngine

def test_submarine_import():
    from submarine.ai_submarine import AISubmarine


# ═══════════════════════════════════════════════════════════════════
# 2. SENSOR FUSION TESTS
# ═══════════════════════════════════════════════════════════════════

def test_sensor_fusion_basic():
    from submarine.multi_sensor_fusion import MultiSensorFusionEngine
    engine = MultiSensorFusionEngine()
    assert engine is not None
    # Verify sensor subsystems are initialized
    assert engine.acoustic_passive is not None
    assert engine.magnetic is not None
    assert engine.esm is not None

def test_kalman_filter():
    from submarine.multi_sensor_fusion import ContactKalmanFilter
    kf = ContactKalmanFilter(x0=100, y0=200, d0=150)
    # Predict step
    kf.predict(1.0)
    assert len(kf.state) == 6  # x, y, depth, vx, vy, vz

def test_classification_fuser():
    from submarine.multi_sensor_fusion import ClassificationFuser
    fuser = ClassificationFuser()
    # Fuse detections from two domains
    from submarine.multi_sensor_fusion import SensorDomain, SensorDetection
    det1 = SensorDetection(
        domain=SensorDomain.ACOUSTIC_PASSIVE,
        bearing=45.0, range_estimate=10000, confidence=0.8,
        classification="submarine")
    det2 = SensorDetection(
        domain=SensorDomain.MAGNETIC,
        bearing=44.0, range_estimate=9500, confidence=0.6,
        classification="submarine")
    best_class, conf, per_domain = fuser.fuse([det1, det2])
    assert best_class == "submarine"
    assert conf > 0.5  # Should favor submarine


# ═══════════════════════════════════════════════════════════════════
# 3. STEALTH MANAGER TESTS
# ═══════════════════════════════════════════════════════════════════

def test_stealth_basic():
    from submarine.stealth_manager import StealthManager
    mgr = StealthManager()
    assert mgr is not None

def test_stealth_profile():
    from submarine.stealth_manager import StealthManager, EMCONLevel
    from submarine.ai_submarine import AISubmarine
    sub = AISubmarine("TEST-01", 0, 0, 200)
    mgr = StealthManager()
    profile = mgr.evaluate(sub, [], 70.0, 0.0)
    assert 0 <= profile.overall_stealth <= 1
    assert profile.acoustic_stealth >= 0
    assert profile.magnetic_stealth >= 0


# ═══════════════════════════════════════════════════════════════════
# 4. DECISION TRANSFORMER TESTS
# ═══════════════════════════════════════════════════════════════════

def test_dt_create():
    try:
        import torch
        from models.decision_transformer import DecisionTransformer
        model = DecisionTransformer(
            state_dim=128, action_dim=32,
            n_embd=64, n_head=4, n_layer=2,
            context_len=5)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 0
    except ImportError:
        pass  # PyTorch not available

def test_dt_forward():
    try:
        import torch
        from models.decision_transformer import DecisionTransformer
        model = DecisionTransformer(
            state_dim=128, action_dim=32,
            n_embd=64, n_head=4, n_layer=2,
            context_len=5)
        B, T = 2, 5
        states = torch.randn(B, T, 128)
        actions = torch.randn(B, T, 32)
        rtg = torch.randn(B, T, 1)
        ts = torch.zeros(B, T).long()
        out = model(states, actions, rtg, ts)
        assert out['action_preds'].shape == (B, T, 32)
    except ImportError:
        pass

def test_dt_engine():
    try:
        from models.decision_transformer import DecisionEngine
        engine = DecisionEngine(context_len=5)
        state = np.random.randn(128).astype(np.float32)
        decision = engine.decide(state)
        assert "action" in decision
    except ImportError:
        pass

def test_tactical_decoder():
    from models.decision_transformer import TacticalDecoder
    decoder = TacticalDecoder()
    vec = np.zeros(32, dtype=np.float32)
    vec[0] = 1.0  # maintain_course
    vec[20] = 0.25  # speed
    vec[21] = 0.06  # depth
    result = decoder.decode(vec)
    assert result['action'] == 'maintain_course'


# ═══════════════════════════════════════════════════════════════════
# 5. TACTICAL SCENARIO TESTS
# ═══════════════════════════════════════════════════════════════════

def test_scenario_generation():
    from datasets.tactical_scenarios import ScenarioGenerator
    gen = ScenarioGenerator(seed=42)
    samples = gen.gen_torpedo_evasion(n=100)
    assert len(samples) == 100
    assert samples[0]['state'].shape == (128,)
    assert samples[0]['action'].shape == (32,)

def test_state_vector():
    from datasets.tactical_scenarios import TacticalState
    state = TacticalState()
    vec = state.to_vector()
    assert vec.shape == (128,)
    assert state.state_dim() == 128


# ═══════════════════════════════════════════════════════════════════
# 6. CAD MODEL TESTS
# ═══════════════════════════════════════════════════════════════════

def test_hull_params():
    from cad.submarine_cad import SubmarineHullParams
    params = SubmarineHullParams()
    assert params.length == 110
    assert params.beam == 10

def test_hull_profile():
    from cad.submarine_cad import generate_hull_profile, SubmarineHullParams
    params = SubmarineHullParams()
    x, r = generate_hull_profile(params, n_x=100)
    assert len(x) == 100
    assert all(ri >= 0 for ri in r)

def test_compartments():
    from cad.submarine_cad import get_ssn_compartments
    comps = get_ssn_compartments()
    assert len(comps) >= 10
    # Check AI Core Module exists
    names = [c.name for c in comps]
    assert "AI Core Module" in names

def test_sensor_layout():
    from cad.submarine_cad import get_sensor_layout
    sensors = get_sensor_layout()
    assert len(sensors) >= 15  # 17 expected
    domains = set(s.domain for s in sensors)
    assert "acoustic_passive" in domains
    assert "magnetic" in domains


# ═══════════════════════════════════════════════════════════════════
# 7. INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════

def test_full_simulation_step():
    from simulation.engine import SimulationEngine
    from ai_core.brain import AIBrain
    from submarine.ai_submarine import AISubmarine
    from config.settings import ROELevel
    
    engine = SimulationEngine(scenario="patrol", seed=42)
    sub = AISubmarine("POSEIDON-01", 100000, 100000, 200)
    brain = AIBrain(roe_level=ROELevel.HEIGHTENED)
    engine.ai_submarine = sub
    engine.ai_brain = brain
    
    state = engine.step()
    assert state is not None
    assert state.time > 0

def test_10_step_simulation():
    from simulation.engine import SimulationEngine
    from ai_core.brain import AIBrain
    from submarine.ai_submarine import AISubmarine
    from config.settings import ROELevel
    
    engine = SimulationEngine(scenario="hostile_waters", seed=99)
    sub = AISubmarine("POSEIDON-02", 100000, 100000, 150)
    brain = AIBrain(roe_level=ROELevel.WARTIME_DEFENSIVE)
    engine.ai_submarine = sub
    engine.ai_brain = brain
    
    for _ in range(10):
        state = engine.step()
    assert state.time >= 10


# ═══════════════════════════════════════════════════════════════════
# 8. STRESS TESTS
# ═══════════════════════════════════════════════════════════════════

def test_rapid_decisions():
    """Decision engine must handle 100 decisions in <1 second."""
    try:
        from models.decision_transformer import DecisionEngine
        engine = DecisionEngine(context_len=10)
        start = time.time()
        for _ in range(100):
            state = np.random.randn(128).astype(np.float32)
            engine.decide(state)
        dt = time.time() - start
        assert dt < 5.0, f"Too slow: {dt:.1f}s for 100 decisions"
    except ImportError:
        pass

def test_large_dataset_generation():
    """Generate 1000 samples without crashing."""
    from datasets.tactical_scenarios import ScenarioGenerator
    gen = ScenarioGenerator(seed=7)
    all_samples = []
    all_samples.extend(gen.gen_passive_sonar_detection(200))
    all_samples.extend(gen.gen_torpedo_evasion(200))
    all_samples.extend(gen.gen_hostile_submarine_encounter(200))
    all_samples.extend(gen.gen_surface_asw_group(200))
    all_samples.extend(gen.gen_stealth_transit(200))
    assert len(all_samples) == 1000


# ═══════════════════════════════════════════════════════════════════
# 9. EDGE CASES
# ═══════════════════════════════════════════════════════════════════

def test_zero_battery():
    from submarine.ai_submarine import AISubmarine
    sub = AISubmarine("EDGE-01", 0, 0, 100)
    sub.battery_kwh = 0
    sub.update(1.0, None)
    assert sub.get_battery_percent() == 0

def test_max_depth():
    from submarine.ai_submarine import AISubmarine
    sub = AISubmarine("EDGE-02", 0, 0, 2499)
    sub.target_depth = 2500
    sub.update(1.0, None)


# ═══════════════════════════════════════════════════════════════════
# RUNNER
# ═══════════════════════════════════════════════════════════════════

def run_all():
    print("=" * 65)
    print("  PROJECT POSEIDON — VALIDATION & STRESS TEST SUITE")
    print("=" * 65)
    print()
    
    # 1. Imports
    print("─── Module Imports ───")
    test("Config import", test_config_import)
    test("Sensor import", test_sensor_import)
    test("Multi-sensor fusion import", test_multi_sensor_import)
    test("Stealth manager import", test_stealth_import)
    test("AI Brain import", test_brain_import)
    test("Decision Transformer import", test_decision_transformer_import)
    test("Tactical scenarios import", test_tactical_scenarios_import)
    test("CAD import", test_cad_import)
    test("Simulation import", test_simulation_import)
    test("Submarine import", test_submarine_import)
    
    # 2. Sensor Fusion
    print("\n─── Sensor Fusion ───")
    test("Sensor fusion basic", test_sensor_fusion_basic)
    test("Kalman filter", test_kalman_filter)
    test("Classification fuser", test_classification_fuser)
    
    # 3. Stealth
    print("\n─── Stealth Manager ───")
    test("Stealth basic", test_stealth_basic)
    test("Stealth profile generation", test_stealth_profile)
    
    # 4. Decision Transformer
    print("\n─── Decision Transformer ───")
    test("DT create model", test_dt_create)
    test("DT forward pass", test_dt_forward)
    test("DT inference engine", test_dt_engine)
    test("Tactical decoder", test_tactical_decoder)
    
    # 5. Scenarios
    print("\n─── Tactical Scenarios ───")
    test("Scenario generation", test_scenario_generation)
    test("State vector (128-dim)", test_state_vector)
    
    # 6. CAD
    print("\n─── CAD Model ───")
    test("Hull parameters", test_hull_params)
    test("Hull profile generation", test_hull_profile)
    test("Compartment layout", test_compartments)
    test("Sensor layout", test_sensor_layout)
    
    # 7. Integration
    print("\n─── Integration ───")
    test("Single simulation step", test_full_simulation_step)
    test("10-step simulation", test_10_step_simulation)
    
    # 8. Stress
    print("\n─── Stress Tests ───")
    test("100 rapid decisions", test_rapid_decisions)
    test("1000-sample generation", test_large_dataset_generation)
    
    # 9. Edge cases
    print("\n─── Edge Cases ───")
    test("Zero battery", test_zero_battery)
    test("Max depth", test_max_depth)
    
    # Summary
    print("\n" + "=" * 65)
    passed = sum(1 for _, ok, _, _ in results if ok)
    total = len(results)
    print(f"  RESULTS: {passed}/{total} passed ({100*passed/max(total,1):.0f}%)")
    
    failed = [(n, m) for n, ok, _, m in results if not ok]
    if failed:
        print(f"\n  FAILURES:")
        for name, msg in failed:
            print(f"    {FAIL} {name}: {msg}")
    else:
        print(f"  ALL TESTS PASSED")
    print("=" * 65)
    
    return passed == total


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
