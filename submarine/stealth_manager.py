"""
PROJECT POSEIDON - Stealth Management System
================================================
The enemy must NOT detect us. This is a nuclear submarine —
our survival depends on remaining invisible across ALL 10 sensor domains.

This system continuously computes our own detectability profile and
recommends actions to minimize our signature. It manages:

1. ACOUSTIC STEALTH   — speed management, machinery quieting, prop cavitation avoidance
2. MAGNETIC STEALTH   — degaussing coils, depth management
3. EMR STEALTH        — total emission control (EMCON), no radar/radio transmissions
4. THERMAL STEALTH    — reactor coolant management, thermal wake masking
5. PRESSURE STEALTH   — speed/depth combo to minimize Bernoulli hump
6. CHEMICAL STEALTH   — waste management, coolant containment
7. HYDRODYNAMIC STEALTH — speed/depth to minimize wake signature
8. BIOLUMINESCENCE STEALTH — depth management (go deep enough to avoid plankton layer)
9. VISUAL STEALTH     — depth management (below optical detection threshold)
10. COUNTER-DETECTION — monitor if we have been detected, execute evasion

The stealth score is 0.0 (fully exposed) to 1.0 (completely invisible).
The AI brain uses this to make speed/depth/course decisions.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum, auto

from config.settings import OCEAN, SUBMARINE, AI


class StealthDomain(Enum):
    ACOUSTIC = "acoustic"
    MAGNETIC = "magnetic"
    ELECTROMAGNETIC = "electromagnetic"
    THERMAL = "thermal"
    PRESSURE = "pressure"
    CHEMICAL = "chemical"
    HYDRODYNAMIC = "hydrodynamic"
    BIOLUMINESCENCE = "bioluminescence"
    VISUAL = "visual"


class EMCONLevel(Enum):
    """Emission Control levels."""
    EMCON_ALPHA = "alpha"     # Total silence — no emissions of any kind
    EMCON_BRAVO = "bravo"     # Minimal emissions — essential comms only
    EMCON_CHARLIE = "charlie" # Restricted — passive sensors, burst comms
    EMCON_DELTA = "delta"     # Normal ops — all systems available


class StealthAction(Enum):
    """Recommended stealth actions."""
    REDUCE_SPEED = "reduce_speed"
    GO_DEEPER = "go_deeper"
    GO_SHALLOWER = "go_shallower"
    ACTIVATE_DEGAUSSING = "activate_degaussing"
    STOP_ACTIVE_SONAR = "stop_active_sonar"
    ENGAGE_EMCON = "engage_emcon"
    REDUCE_REACTOR_OUTPUT = "reduce_reactor_output"
    DEPLOY_COUNTERMEASURES = "deploy_countermeasures"
    COURSE_CHANGE = "course_change"
    GO_SILENT = "go_silent"
    ENTER_THERMAL_LAYER = "enter_thermal_layer"
    MASK_WITH_SHIPPING = "mask_with_shipping"


@dataclass
class StealthProfile:
    """Complete stealth assessment across all domains."""
    # Per-domain scores (0 = fully exposed, 1 = invisible)
    acoustic_stealth: float = 1.0
    magnetic_stealth: float = 1.0
    electromagnetic_stealth: float = 1.0
    thermal_stealth: float = 1.0
    pressure_stealth: float = 1.0
    chemical_stealth: float = 1.0
    hydrodynamic_stealth: float = 1.0
    bioluminescence_stealth: float = 1.0
    visual_stealth: float = 1.0
    
    # Overall composite score
    overall_stealth: float = 1.0
    
    # Weakest domain (the one most likely to give us away)
    weakest_domain: str = ""
    weakest_score: float = 1.0
    
    # Detection risk by enemy type
    detection_risk_vs_submarine: float = 0.0
    detection_risk_vs_surface: float = 0.0
    detection_risk_vs_aircraft: float = 0.0
    detection_risk_vs_torpedo: float = 0.0
    
    # Recommended actions
    recommended_actions: List[StealthAction] = field(default_factory=list)
    recommended_speed: float = 0.0
    recommended_depth: float = 0.0
    
    # Emission state
    emcon_level: EMCONLevel = EMCONLevel.EMCON_CHARLIE
    active_sonar_safe: bool = False
    radar_safe: bool = False
    comms_safe: bool = False
    
    # Counter-detection alerts
    likely_detected: bool = False
    detection_confidence: float = 0.0
    detected_by_bearing: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "overall": round(self.overall_stealth, 3),
            "acoustic": round(self.acoustic_stealth, 3),
            "magnetic": round(self.magnetic_stealth, 3),
            "electromagnetic": round(self.electromagnetic_stealth, 3),
            "thermal": round(self.thermal_stealth, 3),
            "pressure": round(self.pressure_stealth, 3),
            "chemical": round(self.chemical_stealth, 3),
            "hydrodynamic": round(self.hydrodynamic_stealth, 3),
            "bioluminescence": round(self.bioluminescence_stealth, 3),
            "visual": round(self.visual_stealth, 3),
            "weakest_domain": self.weakest_domain,
            "weakest_score": round(self.weakest_score, 3),
            "detection_risk_vs_sub": round(self.detection_risk_vs_submarine, 3),
            "detection_risk_vs_surface": round(self.detection_risk_vs_surface, 3),
            "likely_detected": self.likely_detected,
            "emcon": self.emcon_level.value,
            "recommended_speed_kt": round(self.recommended_speed, 1),
            "recommended_depth_m": round(self.recommended_depth, 0),
            "actions": [a.value for a in self.recommended_actions],
        }


# ═══════════════════════════════════════════════════════════════════════
# DOMAIN STEALTH CALCULATORS
# ═══════════════════════════════════════════════════════════════════════

def _compute_acoustic_stealth(speed: float, depth: float,
                               is_silent: bool, ocean_noise: float,
                               machinery_state: str) -> float:
    """
    Acoustic stealth depends on:
    - Speed: cavitation starts at ~5 kt at depth, lower at shallow
    - Machinery state: "ultra_quiet" / "normal" / "loud"
    - Ocean noise: higher ambient = better masking
    - Below thermocline: +bonus
    """
    # Base noise from speed (exponential growth)
    speed_kt = speed
    silent_speed = SUBMARINE.silent_speed  # 2 kt
    
    if speed_kt <= silent_speed and is_silent:
        speed_score = 0.98
    elif speed_kt <= silent_speed:
        speed_score = 0.92
    elif speed_kt <= 5:
        speed_score = 0.85 - (speed_kt - silent_speed) * 0.05
    elif speed_kt <= 10:
        speed_score = 0.7 - (speed_kt - 5) * 0.06
    elif speed_kt <= 15:
        speed_score = 0.4 - (speed_kt - 10) * 0.05
    elif speed_kt <= 20:
        speed_score = 0.15 - (speed_kt - 15) * 0.02
    else:
        speed_score = max(0.01, 0.05 - (speed_kt - 20) * 0.01)
    
    # Cavitation depth penalty (shallow = worse)
    if depth < 50:
        cavitation_penalty = 0.15
    elif depth < 100:
        cavitation_penalty = 0.08
    elif depth < 200:
        cavitation_penalty = 0.03
    else:
        cavitation_penalty = 0.0
    
    if speed_kt > 8:
        speed_score -= cavitation_penalty
    
    # Thermocline bonus
    thermo_bonus = 0.1 if depth > OCEAN.THERMAL_LAYER_DEPTH else 0.0
    
    # Machinery state
    if machinery_state == "ultra_quiet":
        mach_bonus = 0.05
    elif is_silent:
        mach_bonus = 0.03
    else:
        mach_bonus = 0.0
    
    # Ocean noise masking (louder ocean = harder to detect us)
    noise_bonus = min(0.1, (ocean_noise - 60) / 200)
    
    return max(0.0, min(1.0,
        speed_score + thermo_bonus + mach_bonus + noise_bonus))


def _compute_magnetic_stealth(depth: float, degaussing_active: bool,
                                time_since_degauss: float) -> float:
    """
    Magnetic signature reduces with depth (MAD range ~3km).
    Degaussing coils reduce residual magnetism.
    """
    # Deep = harder to detect magnetically
    if depth > 500:
        depth_score = 0.95
    elif depth > 300:
        depth_score = 0.85
    elif depth > 150:
        depth_score = 0.70
    elif depth > 50:
        depth_score = 0.55
    else:
        depth_score = 0.30  # very shallow, MAD aircraft can find us
    
    # Degaussing effect decays over time
    if degaussing_active:
        degauss_bonus = 0.15
    elif time_since_degauss < 3600:
        degauss_bonus = 0.10 * (1 - time_since_degauss / 3600)
    else:
        degauss_bonus = 0.0
    
    return min(1.0, depth_score + degauss_bonus)


def _compute_em_stealth(emcon_level: EMCONLevel, depth: float,
                          mast_deployed: bool) -> float:
    """
    Electromagnetic stealth — no radar/radio emissions.
    EMCON level determines what's transmitting.
    Being deep with no mast = perfect EM stealth.
    """
    if depth > 30 and not mast_deployed:
        return 0.99  # Nothing to detect electromagnetically
    
    if emcon_level == EMCONLevel.EMCON_ALPHA:
        return 0.97
    elif emcon_level == EMCONLevel.EMCON_BRAVO:
        return 0.85
    elif emcon_level == EMCONLevel.EMCON_CHARLIE:
        return 0.70
    else:  # DELTA
        return 0.40  # all systems emitting


def _compute_thermal_stealth(speed: float, depth: float,
                               reactor_power_pct: float) -> float:
    """
    Thermal plume from reactor coolant discharge.
    Deeper = more mixing. Lower power = less heat.
    """
    # Reactor power contributes directly
    thermal_output = reactor_power_pct / 100  # 0 to 1
    
    # Depth-dependent mixing (deeper = more dilution)
    if depth > 300:
        mixing = 0.9
    elif depth > 150:
        mixing = 0.7
    elif depth > 50:
        mixing = 0.5
    else:
        mixing = 0.2  # shallow, plume visible to IR sensors
    
    # Speed causes more spread but also more detectable turbulence
    speed_factor = 1.0 - min(0.3, speed / 50)
    
    stealth = mixing * speed_factor * (1 - 0.5 * thermal_output)
    return max(0.0, min(1.0, stealth))


def _compute_pressure_stealth(speed: float, depth: float,
                                 displacement: float) -> float:
    """
    Bernoulli hump / pressure wave signature.
    Proportional to speed^2 * displacement.
    Deep water = less detectable pressure waves at surface.
    """
    if speed < 2:
        return 0.98  # nearly invisible at very low speed
    
    pressure_sig = (speed ** 2) * displacement * 1e-8
    
    # Depth attenuation
    if depth > 500:
        depth_factor = 0.95
    elif depth > 200:
        depth_factor = 0.80
    elif depth > 100:
        depth_factor = 0.60
    elif depth > 50:
        depth_factor = 0.40
    else:
        depth_factor = 0.20
    
    stealth = depth_factor * max(0, 1 - pressure_sig)
    return max(0.0, min(1.0, stealth))


def _compute_chemical_stealth(depth: float, waste_mgmt_active: bool,
                                reactor_containment_pct: float) -> float:
    """
    Chemical trace management.
    99.99% containment still leaks at ppb levels.
    """
    containment = reactor_containment_pct / 100  # 0.999 = good
    base = containment * 0.85
    
    if waste_mgmt_active:
        base += 0.1
    
    # Deeper = more dilution
    if depth > 300:
        base += 0.05
    elif depth < 50:
        base -= 0.05
    
    return max(0.0, min(1.0, base))


def _compute_hydrodynamic_stealth(speed: float, depth: float) -> float:
    """
    Internal wave / Kelvin wake suppression.
    Speed and depth are primary factors.
    """
    if speed < 3:
        return 0.95
    
    # Froude number analog
    wake_strength = speed ** 2 / max(depth, 10) * 0.001
    
    if depth > 200:
        depth_bonus = 0.3
    elif depth > 100:
        depth_bonus = 0.15
    else:
        depth_bonus = 0.0
    
    stealth = max(0, 1 - wake_strength) + depth_bonus
    return max(0.0, min(1.0, stealth))


def _compute_biolum_stealth(depth: float, speed: float,
                              is_night: bool) -> float:
    """
    Bioluminescence detection — plankton disturbed by hull passage.
    Only relevant in shallow water at night.
    """
    if depth > 100:
        return 0.99  # too deep for bioluminescence
    if not is_night:
        return 0.95  # hard to see in daylight
    
    # Shallower + faster = more visible
    depth_factor = depth / 100  # 0..1
    speed_factor = max(0, 1 - speed / 20)
    
    return max(0.0, min(1.0, 0.3 + 0.35 * depth_factor + 0.35 * speed_factor))


def _compute_visual_stealth(depth: float, water_clarity: float) -> float:
    """
    Visual detection (aircraft, satellite, shallow water).
    Depth and water turbidity are key.
    """
    if depth > 80:
        return 0.99  # too deep for visual
    
    # Clear water (Secchi depth ~40m in open ocean)
    visual_depth = water_clarity * 40  # meters of visibility
    
    if depth > visual_depth:
        return 0.95
    
    stealth = 0.2 + 0.8 * (depth / max(visual_depth, 1))
    return max(0.0, min(1.0, stealth))


# ═══════════════════════════════════════════════════════════════════════
# COUNTER-DETECTION MONITOR
# ═══════════════════════════════════════════════════════════════════════

class CounterDetectionMonitor:
    """
    Monitors for signs that we have been detected by the enemy:
    - Sudden course changes toward us
    - Active sonar pings aimed at us
    - Aircraft overhead (magnetic anomaly detection runs)
    - Torpedo in the water
    """
    def __init__(self):
        self.detection_confidence = 0.0
        self.indicators = []
        self.torpedo_alert = False
        self.active_sonar_pings_heard = 0
        self.aircraft_overhead = False

    def assess(self, contacts, submarine, sim_time) -> Tuple[bool, float, str]:
        """
        Returns (likely_detected, confidence, primary_indicator).
        """
        self.indicators = []
        self.torpedo_alert = False
        
        threat_score = 0.0
        
        for contact in contacts:
            # Torpedo heading toward us
            if contact.classification == "torpedo" and contact.is_closing:
                self.torpedo_alert = True
                threat_score += 0.9
                self.indicators.append("TORPEDO_INBOUND")
            
            # Active sonar from another vessel hitting us
            if contact.uses_active_sonar and contact.range_estimate < 30000:
                threat_score += 0.3
                self.active_sonar_pings_heard += 1
                self.indicators.append("ACTIVE_SONAR_DETECTED")
            
            # Warship turning toward us
            if (contact.classification == "surface_warship" and 
                contact.is_closing and contact.closing_rate > 5):
                threat_score += 0.2
                self.indicators.append("WARSHIP_CLOSING")
            
            # Enemy submarine closing
            if (contact.classification == "submarine" and
                contact.is_closing and contact.range_estimate < 15000):
                threat_score += 0.4
                self.indicators.append("HOSTILE_SUB_CLOSING")
        
        self.detection_confidence = min(1.0, threat_score)
        likely = self.detection_confidence > 0.5
        primary = self.indicators[0] if self.indicators else "none"
        
        return likely, self.detection_confidence, primary


# ═══════════════════════════════════════════════════════════════════════
# STEALTH MANAGER — THE COMPLETE SYSTEM
# ═══════════════════════════════════════════════════════════════════════

class StealthManager:
    """
    The complete stealth management system.
    Continuously evaluates our detectability and recommends actions.
    """
    
    # Domain weights for overall stealth score
    DOMAIN_WEIGHTS = {
        "acoustic": 0.35,       # Most important — primary ASW sensor
        "magnetic": 0.12,
        "electromagnetic": 0.10,
        "thermal": 0.10,
        "pressure": 0.08,
        "chemical": 0.07,
        "hydrodynamic": 0.08,
        "bioluminescence": 0.04,
        "visual": 0.06,
    }

    def __init__(self):
        self.counter_detection = CounterDetectionMonitor()
        self.emcon_level = EMCONLevel.EMCON_CHARLIE
        self.degaussing_active = False
        self.time_since_degauss = 0.0
        self.waste_mgmt_active = True
        self.reactor_containment = 99.97  # percent
        self.reactor_power = 25.0         # percent
        self.mast_deployed = False
        self.is_night = False
        self.water_clarity = 0.7          # 0-1 (1=crystal clear)
        self.machinery_state = "normal"   # "ultra_quiet", "normal", "loud"
        self.profile_history: List[StealthProfile] = []

    def evaluate(self, submarine, contacts, ocean_noise: float,
                 sim_time: float) -> StealthProfile:
        """
        Compute complete stealth profile for current state.
        """
        speed = submarine.speed
        depth = submarine.depth
        is_silent = getattr(submarine, 'is_silent', False)
        displacement = getattr(submarine, 'displacement',
                                SUBMARINE.displacement if hasattr(SUBMARINE, 'displacement') else 8000)
        
        # Time of day estimation
        hour = (sim_time / 3600) % 24
        self.is_night = hour < 6 or hour > 18
        
        # Compute each domain
        acoustic = _compute_acoustic_stealth(
            speed, depth, is_silent, ocean_noise, self.machinery_state)
        magnetic = _compute_magnetic_stealth(
            depth, self.degaussing_active, self.time_since_degauss)
        em = _compute_em_stealth(
            self.emcon_level, depth, self.mast_deployed)
        thermal = _compute_thermal_stealth(
            speed, depth, self.reactor_power)
        pressure = _compute_pressure_stealth(
            speed, depth, displacement)
        chemical = _compute_chemical_stealth(
            depth, self.waste_mgmt_active, self.reactor_containment)
        hydro = _compute_hydrodynamic_stealth(speed, depth)
        biolum = _compute_biolum_stealth(depth, speed, self.is_night)
        visual = _compute_visual_stealth(depth, self.water_clarity)
        
        # Find weakest
        scores = {
            "acoustic": acoustic, "magnetic": magnetic,
            "electromagnetic": em, "thermal": thermal,
            "pressure": pressure, "chemical": chemical,
            "hydrodynamic": hydro, "bioluminescence": biolum,
            "visual": visual,
        }
        weakest_domain = min(scores, key=scores.get)
        weakest_score = scores[weakest_domain]
        
        # Weighted overall
        overall = sum(
            scores[d] * self.DOMAIN_WEIGHTS[d]
            for d in scores
        )
        
        # Counter-detection
        likely_detected, det_conf, det_indicator = \
            self.counter_detection.assess(contacts, submarine, sim_time)
        
        # Generate recommendations
        actions = self._generate_recommendations(
            scores, speed, depth, is_silent, contacts)
        rec_speed, rec_depth = self._optimal_speed_depth(scores, depth)
        
        # Detection risk vs different enemy types
        # Submarines primarily use acoustic, surface uses sonar + MAD,
        # aircraft uses MAD + visual + radar
        risk_vs_sub = 1 - (0.7 * acoustic + 0.15 * pressure + 0.15 * hydro)
        risk_vs_surface = 1 - (0.4 * acoustic + 0.25 * magnetic + 0.2 * em + 0.15 * thermal)
        risk_vs_air = 1 - (0.35 * magnetic + 0.25 * visual + 0.2 * em + 0.2 * thermal)
        risk_vs_torp = 1 - (0.8 * acoustic + 0.1 * magnetic + 0.1 * pressure)
        
        profile = StealthProfile(
            acoustic_stealth=acoustic,
            magnetic_stealth=magnetic,
            electromagnetic_stealth=em,
            thermal_stealth=thermal,
            pressure_stealth=pressure,
            chemical_stealth=chemical,
            hydrodynamic_stealth=hydro,
            bioluminescence_stealth=biolum,
            visual_stealth=visual,
            overall_stealth=overall,
            weakest_domain=weakest_domain,
            weakest_score=weakest_score,
            detection_risk_vs_submarine=max(0, risk_vs_sub),
            detection_risk_vs_surface=max(0, risk_vs_surface),
            detection_risk_vs_aircraft=max(0, risk_vs_air),
            detection_risk_vs_torpedo=max(0, risk_vs_torp),
            recommended_actions=actions,
            recommended_speed=rec_speed,
            recommended_depth=rec_depth,
            emcon_level=self.emcon_level,
            active_sonar_safe=overall > 0.7,
            radar_safe=depth > 20 and not self.mast_deployed,
            comms_safe=self.emcon_level != EMCONLevel.EMCON_ALPHA,
            likely_detected=likely_detected,
            detection_confidence=det_conf,
        )
        
        # Keep history
        self.profile_history.append(profile)
        if len(self.profile_history) > 500:
            self.profile_history = self.profile_history[-200:]
        
        return profile

    def _generate_recommendations(self, scores: Dict, speed: float,
                                   depth: float, is_silent: bool,
                                   contacts) -> List[StealthAction]:
        actions = []
        
        # Acoustic is low → slow down
        if scores["acoustic"] < 0.6 and speed > 3:
            actions.append(StealthAction.REDUCE_SPEED)
        if scores["acoustic"] < 0.4 and not is_silent:
            actions.append(StealthAction.GO_SILENT)
        
        # Magnetic is low → go deeper or degauss
        if scores["magnetic"] < 0.5:
            if depth < 200:
                actions.append(StealthAction.GO_DEEPER)
            if not self.degaussing_active:
                actions.append(StealthAction.ACTIVATE_DEGAUSSING)
        
        # EM is low → EMCON
        if scores["electromagnetic"] < 0.5:
            actions.append(StealthAction.ENGAGE_EMCON)
        
        # Thermal is low → reduce reactor
        if scores["thermal"] < 0.5:
            actions.append(StealthAction.REDUCE_REACTOR_OUTPUT)
        
        # Visual is low → go deeper
        if scores["visual"] < 0.5 and depth < 80:
            actions.append(StealthAction.GO_DEEPER)
        
        # Use thermocline for acoustic cover
        if (scores["acoustic"] < 0.7 and 
            depth < OCEAN.THERMAL_LAYER_DEPTH):
            actions.append(StealthAction.ENTER_THERMAL_LAYER)
        
        # Counter-detection trigger
        if self.counter_detection.torpedo_alert:
            actions.append(StealthAction.DEPLOY_COUNTERMEASURES)
            actions.append(StealthAction.COURSE_CHANGE)
        
        return actions

    def _optimal_speed_depth(self, scores: Dict, current_depth: float
                              ) -> Tuple[float, float]:
        """Compute optimal speed and depth for maximum stealth."""
        # Optimal speed is always as slow as practical
        if scores["acoustic"] > 0.8:
            opt_speed = 5.0
        elif scores["acoustic"] > 0.5:
            opt_speed = 3.0
        else:
            opt_speed = SUBMARINE.silent_speed  # 2 kt
        
        # Optimal depth balances all domains
        if scores["magnetic"] < 0.6 or scores["visual"] < 0.6:
            opt_depth = max(250, current_depth)
        elif scores["acoustic"] < 0.6:
            # Get below thermocline
            opt_depth = OCEAN.THERMAL_LAYER_DEPTH + 50
        else:
            opt_depth = max(150, current_depth)
        
        opt_depth = min(opt_depth, SUBMARINE.max_depth * 0.8)
        
        return opt_speed, opt_depth

    def set_emcon(self, level: EMCONLevel):
        self.emcon_level = level

    def activate_degaussing(self):
        self.degaussing_active = True
        self.time_since_degauss = 0

    def set_machinery_state(self, state: str):
        assert state in ("ultra_quiet", "normal", "loud")
        self.machinery_state = state

    def deploy_mast(self):
        self.mast_deployed = True

    def retract_mast(self):
        self.mast_deployed = False

    def get_stealth_summary(self) -> Dict:
        if not self.profile_history:
            return {"status": "no_data"}
        latest = self.profile_history[-1]
        return latest.to_dict()
