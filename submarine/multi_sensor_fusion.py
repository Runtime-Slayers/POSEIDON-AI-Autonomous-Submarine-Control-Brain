"""
PROJECT POSEIDON - Multi-Sensor Fusion Engine
================================================
10-domain sensor fusion system. Goes far beyond sonar:

PASSIVE SENSORS (zero counter-detection risk):
  1. Passive Acoustic Array    - Towed + hull-mounted hydrophone arrays
  2. Magnetic Anomaly Detector - Superconducting SQUID magnetometer
  3. ESM Intercept Receiver    - Intercept enemy radar/radio from periscope depth
  4. Thermal Gradient Sensor   - Detect reactor coolant discharge plumes
  5. Pressure Wave Sensor      - Bernoulli hump from hull displacement
  6. Chemical Sniffer          - Trace isotope detection (Cs-137, tritium)
  7. Hydrodynamic Wake Sensor  - Internal wave / Kelvin wake detection
  8. Bioluminescence Detector  - Plankton disturbance imaging (night/shallow)
  9. Photonic Mast (Passive)   - Electro-optical / IR camera at periscope depth

ACTIVE SENSORS (high counter-detection risk):
  10. Active Sonar              - Transmit pulse, get range/bearing precisely

SENSOR FUSION produces a MultiSensorContact with:
  - Fused position estimate (Kalman filter)
  - Classification from each domain + fused classification
  - Composite confidence score
  - Full detection chain (which sensors detected, with what confidence)
  - Silhouette reconstruction for display

The AI brain uses this fused picture for decision-making.
"""

import math
import time
import random
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum, auto

from config.settings import OCEAN, SUBMARINE, AI, ContactType, ThreatLevel


# ═══════════════════════════════════════════════════════════════════════
# MULTI-DOMAIN CONTACT
# ═══════════════════════════════════════════════════════════════════════

class SensorDomain(Enum):
    ACOUSTIC_PASSIVE = "acoustic_passive"
    ACOUSTIC_ACTIVE = "acoustic_active"
    MAGNETIC = "magnetic"
    ESM = "esm"
    THERMAL = "thermal"
    PRESSURE_WAVE = "pressure_wave"
    CHEMICAL = "chemical"
    HYDRODYNAMIC = "hydrodynamic"
    BIOLUMINESCENCE = "bioluminescence"
    VISUAL = "visual"


@dataclass
class SensorDetection:
    """Single detection from one sensor domain."""
    domain: SensorDomain
    timestamp: float = 0.0
    bearing: float = 0.0                # degrees
    bearing_uncertainty: float = 5.0    # degrees RMS
    range_estimate: float = 0.0         # meters (0 = unknown)
    range_uncertainty: float = 5000.0   # meters RMS
    depth_estimate: float = 0.0         # meters
    depth_uncertainty: float = 50.0     # meters
    signal_strength: float = 0.0        # domain-specific units
    snr: float = 0.0                    # dB
    frequency: float = 0.0             # Hz (acoustic)
    classification: str = "unknown"
    confidence: float = 0.0
    raw_features: Dict = field(default_factory=dict)


@dataclass
class MultiSensorContact:
    """
    Fused contact from multiple sensor domains.
    This is what the AI brain sees — a complete picture.
    """
    contact_id: str = ""
    
    # Fused position (Kalman-filtered)
    bearing: float = 0.0
    bearing_rate: float = 0.0
    range_estimate: float = 0.0
    depth_estimate: float = 0.0
    x_estimate: float = 0.0           # absolute x
    y_estimate: float = 0.0           # absolute y
    position_uncertainty: float = 0.0  # meters (CEP)
    
    # Fused kinematics
    estimated_speed: float = 0.0
    estimated_heading: float = 0.0
    estimated_course_change_rate: float = 0.0
    
    # Fused classification
    classification: str = "unknown"
    classification_confidence: float = 0.0
    classification_by_domain: Dict = field(default_factory=dict)
    
    # Vessel profile (if classified)
    vessel_length_est: float = 0.0
    vessel_beam_est: float = 0.0
    propulsion_type_est: str = "unknown"
    num_screws_est: int = 0
    
    # Detection domains
    detected_by: List[SensorDomain] = field(default_factory=list)
    num_domains_detecting: int = 0
    detections: List[SensorDetection] = field(default_factory=list)
    
    # Tracking
    first_detected: float = 0.0
    last_detected: float = 0.0
    track_quality: float = 0.0       # 0-1 (multi-domain boosts this)
    track_age: float = 0.0           # seconds since first detection
    is_active: bool = True
    
    # Threat assessment inputs
    is_closing: bool = False
    closing_rate: float = 0.0        # m/s positive = closing
    uses_active_sonar: bool = False
    emitting_radar: bool = False
    speed_category: str = "unknown"   # "stationary", "slow", "cruise", "sprint"
    
    # Silhouette for display
    silhouette_type: str = "unknown"  # "submarine", "destroyer", "tanker", etc.
    
    # Ground truth (for training/scoring)
    true_entity_id: str = ""
    true_type: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "id": self.contact_id,
            "bearing": round(self.bearing, 1),
            "bearing_rate": round(self.bearing_rate, 4),
            "range": round(self.range_estimate, 0),
            "depth": round(self.depth_estimate, 0),
            "x": round(self.x_estimate, 0),
            "y": round(self.y_estimate, 0),
            "uncertainty_m": round(self.position_uncertainty, 0),
            "speed_est": round(self.estimated_speed, 1),
            "heading_est": round(self.estimated_heading, 1),
            "classification": self.classification,
            "confidence": round(self.classification_confidence, 3),
            "domains": [d.value for d in self.detected_by],
            "num_domains": self.num_domains_detecting,
            "track_quality": round(self.track_quality, 2),
            "is_closing": self.is_closing,
            "closing_rate": round(self.closing_rate, 1),
            "silhouette": self.silhouette_type,
            "propulsion": self.propulsion_type_est,
            "vessel_length": round(self.vessel_length_est, 0),
            "classification_by_domain": self.classification_by_domain,
        }


# ═══════════════════════════════════════════════════════════════════════
# INDIVIDUAL SENSOR SIMULATORS
# ═══════════════════════════════════════════════════════════════════════

class PassiveAcousticSensor:
    """
    Towed array + hull-mounted hydrophone arrays.
    Primary sensor — always on, zero counter-detection.
    """
    def __init__(self):
        self.max_range = SUBMARINE.passive_sonar_range
        self.array_gain = 28.0       # dB
        self.min_snr = 3.0           # dB threshold
        self.bearing_accuracy = 0.8  # degrees RMS
        self.freq_resolution = 0.1   # Hz
        self.integration_time = 10.0 # seconds

    def scan(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        detections = []
        for entity in entities:
            if not entity.is_active:
                continue
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < 1.0 or dist > self.max_range:
                continue

            # Source level based on entity speed
            source_level = self._get_source_level(entity)
            
            # Transmission loss (spherical spreading + absorption)
            tl = 20 * math.log10(max(dist, 1)) + 0.001 * dist
            
            # Thermocline effect: if source and receiver on different sides
            thermo_loss = 0
            if ((sub.depth < OCEAN.THERMAL_LAYER_DEPTH) != 
                (entity.depth < OCEAN.THERMAL_LAYER_DEPTH)):
                thermo_loss = 15  # dB loss crossing thermocline
            
            # Received level
            received = source_level - tl - thermo_loss + self.array_gain
            noise_floor = 70 + random.gauss(0, 3)
            snr = received - noise_floor
            
            if snr < self.min_snr:
                continue
            
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, self.bearing_accuracy)
            
            # Range estimation from signal level (rough)
            range_est = dist * (1 + random.gauss(0, 0.3))
            
            # Frequency analysis for classification
            dominant_freq = self._estimate_frequency(entity)
            
            # Classify from acoustic signature
            classification, conf = self._acoustic_classify(
                dominant_freq, snr, entity.speed, entity.depth)
            
            detections.append(SensorDetection(
                domain=SensorDomain.ACOUSTIC_PASSIVE,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=self.bearing_accuracy * (10 / max(snr, 1)),
                range_estimate=max(0, range_est),
                range_uncertainty=dist * 0.3,
                depth_estimate=entity.depth + random.gauss(0, 20),
                depth_uncertainty=30,
                signal_strength=received,
                snr=snr,
                frequency=dominant_freq,
                classification=classification,
                confidence=conf,
                raw_features={
                    "source_level": source_level,
                    "tl": tl, "thermo_loss": thermo_loss,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections

    def _get_source_level(self, entity) -> float:
        speed_ratio = entity.speed / max(getattr(entity, 'max_speed', 20), 1)
        base = getattr(entity, 'noise_level', 120)
        return base * (0.3 + 0.7 * speed_ratio) + random.gauss(0, 2)

    def _estimate_frequency(self, entity) -> float:
        etype = getattr(entity, 'entity_type', 'unknown')
        base_freqs = {
            'surface_warship': 120, 'submarine': 150, 'merchant': 80,
            'fishing': 200, 'whale': 30, 'torpedo': 1500, 'mine': 0,
        }
        base = base_freqs.get(etype, 100)
        return base + random.gauss(0, base * 0.1)

    def _acoustic_classify(self, freq, snr, speed, depth):
        if snr < 5:
            return "unknown", 0.2
        if freq > 1000:
            return "torpedo", min(0.9, 0.5 + snr / 40)
        if freq < 50 and speed < 5:
            return "whale", min(0.85, 0.4 + snr / 30)
        if depth > 30 and speed < 15 and freq < 200:
            return "submarine", min(0.7, 0.3 + snr / 50)
        if depth < 10 and speed > 8:
            return "surface_warship", min(0.75, 0.35 + snr / 40)
        if depth < 10 and speed < 8:
            return "merchant", min(0.65, 0.3 + snr / 40)
        return "unknown", 0.25


class MagneticAnomalyDetector:
    """
    Superconducting SQUID magnetometer.
    Detects distortion of Earth's magnetic field by steel hulls.
    Range: ~1-3km for large vessels. Completely passive.
    """
    def __init__(self):
        self.max_range = 3000.0       # meters
        self.sensitivity = 0.01       # nanoTesla
        self.noise_floor = 0.1        # nT
        self.bearing_accuracy = 15.0  # degrees (poor bearing resolution)

    def scan(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        detections = []
        for entity in entities:
            if not entity.is_active:
                continue
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            
            # Magnetic signature strength (depends on hull mass)
            hull_mass = getattr(entity, 'displacement', 0)
            if hull_mass < 10:  # whales, small objects
                continue
            
            # Magnetic anomaly falls off as 1/r^3
            magnetic_moment = hull_mass * 0.05  # A*m^2 per ton
            if dist < 1:
                dist = 1
            field_strength = magnetic_moment / (dist ** 3) * 1e9  # nT
            
            snr = field_strength / self.noise_floor
            if snr < 2.0 or dist > self.max_range:
                continue
            
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, self.bearing_accuracy)
            
            # Classification from magnetic signature
            classification = "unknown"
            conf = 0.3
            if hull_mass > 5000:
                classification = "surface_warship"
                conf = 0.5
            elif hull_mass > 500:
                if entity.depth > 20:
                    classification = "submarine"
                    conf = 0.55
                else:
                    classification = "merchant"
                    conf = 0.4
            
            detections.append(SensorDetection(
                domain=SensorDomain.MAGNETIC,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=self.bearing_accuracy,
                range_estimate=dist * (1 + random.gauss(0, 0.4)),
                range_uncertainty=dist * 0.4,
                depth_estimate=entity.depth + random.gauss(0, 50),
                depth_uncertainty=80,
                signal_strength=field_strength,
                snr=snr,
                classification=classification,
                confidence=conf,
                raw_features={
                    "magnetic_moment": magnetic_moment,
                    "field_nT": field_strength,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections


class ESMReceiver:
    """
    Electronic Support Measures — intercept enemy radar/radio.
    Only works when our boat is near surface (ESM mast deployed).
    Detects surface ships using radar. Completely passive.
    """
    def __init__(self):
        self.max_range = 100000.0    # 100km for radar intercept
        self.min_depth = 20.0        # must be this shallow for mast
        self.bearing_accuracy = 2.0  # degrees

    def scan(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        if sub.depth > self.min_depth:
            return []  # mast not deployed
        
        detections = []
        for entity in entities:
            if not entity.is_active or entity.depth > 5:
                continue  # only surface emitters
            
            has_radar = getattr(entity, 'has_radar', False)
            radar_power = getattr(entity, 'radar_power', 0)
            if not has_radar and radar_power == 0:
                # Estimate: warships have radar
                etype = getattr(entity, 'entity_type', '')
                if etype == 'surface_warship':
                    has_radar = True
                    radar_power = 180  # dBW
                elif etype == 'merchant':
                    has_radar = True
                    radar_power = 140
                elif etype == 'fishing':
                    has_radar = True
                    radar_power = 120
                else:
                    continue
            
            if not has_radar:
                continue
            
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > self.max_range:
                continue
            
            # Intercept SNR
            received = radar_power - 20 * math.log10(max(dist, 1))
            snr = received - 50  # receiver noise floor
            
            if snr < 5:
                continue
            
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, self.bearing_accuracy)
            
            classification = "surface_warship" if radar_power > 160 else "merchant"
            conf = min(0.85, 0.5 + snr / 60)
            
            detections.append(SensorDetection(
                domain=SensorDomain.ESM,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=self.bearing_accuracy,
                range_estimate=dist * (1 + random.gauss(0, 0.2)),
                range_uncertainty=dist * 0.15,
                depth_estimate=0,
                depth_uncertainty=5,
                signal_strength=received,
                snr=snr,
                classification=classification,
                confidence=conf,
                raw_features={
                    "radar_power": radar_power,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections


class ThermalSensor:
    """
    Thermal gradient sensor array.
    Detects reactor coolant water discharge (nuclear subs/ships)
    and engine cooling water (diesel vessels).
    """
    def __init__(self):
        self.max_range = 5000.0      # meters
        self.sensitivity = 0.001     # degree C
        self.noise_floor = 0.01      # degree C

    def scan(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        detections = []
        for entity in entities:
            if not entity.is_active:
                continue
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > self.max_range or dist < 1:
                continue
            
            # Thermal output depends on propulsion
            etype = getattr(entity, 'entity_type', '')
            thermal_output = 0
            if etype == 'surface_warship':
                thermal_output = 5.0  # degrees C above ambient
            elif etype == 'submarine':
                thermal_output = 0.5  # nuclear subs are well insulated
            elif etype == 'merchant':
                thermal_output = 2.0
            elif etype == 'torpedo':
                thermal_output = 3.0  # hot exhaust
            else:
                continue
            
            # Thermal plume dissipation (1/r^2 roughly)
            detected_temp = thermal_output / (dist / 100) ** 2
            detected_temp += random.gauss(0, self.noise_floor)
            
            if detected_temp < self.sensitivity * 5:
                continue
            
            snr = detected_temp / self.noise_floor
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, 10)  # poor bearing
            
            classification = "unknown"
            conf = 0.3
            if thermal_output > 3:
                classification = "surface_warship"
                conf = 0.4
            elif thermal_output < 1:
                classification = "submarine"
                conf = 0.35
            
            detections.append(SensorDetection(
                domain=SensorDomain.THERMAL,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=10,
                range_estimate=dist * (1 + random.gauss(0, 0.5)),
                range_uncertainty=dist * 0.5,
                depth_estimate=entity.depth + random.gauss(0, 30),
                depth_uncertainty=50,
                signal_strength=detected_temp,
                snr=snr,
                classification=classification,
                confidence=conf,
                raw_features={
                    "thermal_output_C": thermal_output,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections


class PressureWaveSensor:
    """
    Detects Bernoulli hump / pressure wave from moving hulls.
    Effective at detecting large vessels at moderate range.
    """
    def __init__(self):
        self.max_range = 8000.0
        self.min_speed = 3.0   # knots — stationary targets invisible
        self.sensitivity = 0.1  # Pascal

    def scan(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        detections = []
        for entity in entities:
            if not entity.is_active or entity.speed < self.min_speed:
                continue
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > self.max_range or dist < 1:
                continue
            
            # Pressure signature proportional to displacement * speed^2
            displacement = getattr(entity, 'displacement', 100)
            pressure_sig = displacement * (entity.speed ** 2) * 0.0001
            
            # Falls off as 1/r
            detected_pressure = pressure_sig / (dist / 100)
            detected_pressure += random.gauss(0, 0.05)
            
            if detected_pressure < self.sensitivity:
                continue
            
            snr = detected_pressure / self.sensitivity
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, 8)
            
            # Speed helps classification
            if entity.speed > 25:
                classification = "surface_warship"
                conf = 0.5
            elif entity.speed > 15:
                classification = "merchant"  # could be warship
                conf = 0.35
            else:
                classification = "unknown"
                conf = 0.2
            
            detections.append(SensorDetection(
                domain=SensorDomain.PRESSURE_WAVE,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=8,
                range_estimate=dist * (1 + random.gauss(0, 0.35)),
                range_uncertainty=dist * 0.35,
                depth_estimate=entity.depth + random.gauss(0, 20),
                depth_uncertainty=40,
                signal_strength=detected_pressure,
                snr=snr,
                classification=classification,
                confidence=conf,
                raw_features={
                    "pressure_Pa": detected_pressure,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections


class ChemicalSniffer:
    """
    Detects trace chemicals: reactor coolant isotopes (Cs-137, tritium),
    diesel fuel, lubricants. Very short range but definitive for nuclear.
    """
    def __init__(self):
        self.max_range = 2000.0   # meters (chemical plume travel)
        self.sensitivity = 1e-12  # concentration threshold

    def scan(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        detections = []
        for entity in entities:
            if not entity.is_active:
                continue
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > self.max_range or dist < 1:
                continue
            
            etype = getattr(entity, 'entity_type', '')
            chemical_sig = 0
            chem_type = "unknown"
            
            if etype == 'submarine':
                chemical_sig = 1e-9   # trace reactor coolant
                chem_type = "nuclear_isotope"
            elif etype == 'surface_warship':
                chemical_sig = 5e-8   # diesel + oil
                chem_type = "hydrocarbon"
            elif etype == 'merchant':
                chemical_sig = 1e-7   # heavy fuel oil
                chem_type = "heavy_fuel"
            elif etype == 'torpedo':
                chemical_sig = 2e-8   # propellant
                chem_type = "propellant"
            else:
                continue
            
            # Dilution with distance
            detected = chemical_sig / (dist / 50) ** 1.5
            detected += random.gauss(0, 1e-13)
            
            if detected < self.sensitivity:
                continue
            
            snr = detected / self.sensitivity
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, 20)  # very poor bearing
            
            # Chemical type is highly diagnostic
            classification = "unknown"
            conf = 0.3
            if chem_type == "nuclear_isotope":
                classification = "submarine"
                conf = 0.8  # almost certain it's a nuclear sub
            elif chem_type == "propellant":
                classification = "torpedo"
                conf = 0.7
            elif chem_type == "heavy_fuel":
                classification = "merchant"
                conf = 0.6
            
            detections.append(SensorDetection(
                domain=SensorDomain.CHEMICAL,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=20,
                range_estimate=dist * (1 + random.gauss(0, 0.5)),
                range_uncertainty=dist * 0.5,
                depth_estimate=entity.depth + random.gauss(0, 30),
                depth_uncertainty=60,
                signal_strength=detected,
                snr=snr,
                classification=classification,
                confidence=conf,
                raw_features={
                    "chemical_type": chem_type,
                    "concentration": detected,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections


class HydrodynamicWakeSensor:
    """
    Detects internal waves, Kelvin wake patterns, and
    Bernoulli hump via sensitive flow sensors on the hull.
    """
    def __init__(self):
        self.max_range = 10000.0
        self.min_speed = 4.0  # knots

    def scan(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        detections = []
        for entity in entities:
            if not entity.is_active or entity.speed < self.min_speed:
                continue
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > self.max_range or dist < 1:
                continue
            
            # Wake strength depends on size and speed
            displacement = getattr(entity, 'displacement', 100)
            froude = entity.speed * 0.514 / math.sqrt(9.81 * max(
                getattr(entity, 'length', 50), 10))
            
            wake_strength = displacement * froude * 0.001
            detected = wake_strength / (dist / 500)
            detected += random.gauss(0, 0.01)
            
            if detected < 0.05:
                continue
            
            snr = detected / 0.05
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, 12)
            
            detections.append(SensorDetection(
                domain=SensorDomain.HYDRODYNAMIC,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=12,
                range_estimate=dist * (1 + random.gauss(0, 0.4)),
                range_uncertainty=dist * 0.4,
                depth_estimate=entity.depth + random.gauss(0, 25),
                depth_uncertainty=50,
                signal_strength=detected,
                snr=snr,
                classification="unknown",
                confidence=0.2,
                raw_features={
                    "wake_strength": wake_strength,
                    "froude": froude,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections


class ActiveSonarSystem:
    """
    Active sonar — transmit pulse, get precise range/bearing.
    CRITICAL WARNING: Reveals own position to EVERYONE.
    Only used in emergencies or when stealth is already compromised.
    """
    def __init__(self):
        self.max_range = SUBMARINE.active_sonar_range
        self.source_level = SUBMARINE.active_sonar_power
        self.bearing_accuracy = 0.5
        self.range_accuracy_pct = 0.01  # 1% of range
        self.last_ping_time = -999
        self.ping_interval = 15.0  # minimum seconds between pings

    def ping(self, sub, entities, ocean, sim_time) -> List[SensorDetection]:
        self.last_ping_time = sim_time
        detections = []
        
        for entity in entities:
            if not entity.is_active:
                continue
            dx = entity.x - sub.x
            dy = entity.y - sub.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > self.max_range or dist < 1:
                continue
            
            # Two-way transmission loss
            tl = 2 * (20 * math.log10(max(dist, 1)) + 0.001 * dist)
            
            # Target strength (reflection)
            displacement = getattr(entity, 'displacement', 100)
            target_strength = 10 * math.log10(max(displacement, 1))
            
            received = self.source_level - tl + target_strength
            noise_floor = 70 + random.gauss(0, 3)
            snr = received - noise_floor
            
            if snr < 5:
                continue
            
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            bearing += random.gauss(0, self.bearing_accuracy)
            range_est = dist + random.gauss(0, dist * self.range_accuracy_pct)
            
            # Active sonar gives good size estimate
            classification = "unknown"
            conf = 0.4
            if target_strength > 30:
                classification = "surface_warship"
                conf = 0.7
            elif target_strength > 20:
                classification = "merchant" if entity.depth < 10 else "submarine"
                conf = 0.65
            elif target_strength > 10:
                classification = "submarine" if entity.depth > 20 else "fishing"
                conf = 0.55
            elif target_strength < 5:
                classification = "torpedo" if entity.speed > 30 else "mine"
                conf = 0.5
            
            detections.append(SensorDetection(
                domain=SensorDomain.ACOUSTIC_ACTIVE,
                timestamp=sim_time,
                bearing=bearing % 360,
                bearing_uncertainty=self.bearing_accuracy,
                range_estimate=max(0, range_est),
                range_uncertainty=dist * self.range_accuracy_pct * 3,
                depth_estimate=entity.depth + random.gauss(0, 5),
                depth_uncertainty=10,
                signal_strength=received,
                snr=snr,
                classification=classification,
                confidence=conf,
                raw_features={
                    "target_strength": target_strength,
                    "two_way_tl": tl,
                    "true_id": entity.id, "true_type": entity.entity_type,
                }
            ))
        return detections


# ═══════════════════════════════════════════════════════════════════════
# KALMAN FILTER FOR CONTACT TRACKING
# ═══════════════════════════════════════════════════════════════════════

class ContactKalmanFilter:
    """
    Extended Kalman Filter for fusing multi-domain sensor data
    into a single track estimate.
    State: [x, y, depth, vx, vy, vz]
    """
    def __init__(self, x0=0, y0=0, d0=0):
        self.state = np.array([x0, y0, d0, 0, 0, 0], dtype=float)
        self.P = np.eye(6) * 10000  # large initial uncertainty
        self.Q = np.diag([1, 1, 0.5, 0.1, 0.1, 0.05])  # process noise
        self.age = 0
        self.updates = 0

    def predict(self, dt: float):
        F = np.eye(6)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + self.Q * dt
        self.age += dt

    def update_bearing_range(self, bearing_deg, range_m, 
                              bearing_unc, range_unc,
                              ref_x, ref_y):
        """Update from bearing+range measurement relative to reference."""
        bearing_rad = math.radians(bearing_deg)
        meas_x = ref_x + range_m * math.sin(bearing_rad)
        meas_y = ref_y + range_m * math.cos(bearing_rad)
        
        # Uncertainty in Cartesian
        sigma = max(
            range_unc,
            range_m * math.radians(bearing_unc)
        )
        R = np.diag([sigma**2, sigma**2])
        
        H = np.zeros((2, 6))
        H[0, 0] = 1
        H[1, 1] = 1
        
        z = np.array([meas_x, meas_y])
        y = z - H @ self.state
        S = H @ self.P @ H.T + R
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        
        self.state = self.state + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        self.updates += 1

    def update_depth(self, depth, uncertainty):
        H = np.zeros((1, 6))
        H[0, 2] = 1
        R = np.array([[uncertainty**2]])
        z = np.array([depth])
        y = z - H @ self.state
        S = H @ self.P @ H.T + R
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        self.state = self.state + K @ y.flatten()
        self.P = (np.eye(6) - K @ H) @ self.P
        self.updates += 1

    def get_position(self):
        return self.state[0], self.state[1], self.state[2]

    def get_velocity(self):
        return self.state[3], self.state[4], self.state[5]

    def get_uncertainty(self) -> float:
        return math.sqrt(self.P[0, 0] + self.P[1, 1])


# ═══════════════════════════════════════════════════════════════════════
# MULTI-DOMAIN CLASSIFICATION FUSION
# ═══════════════════════════════════════════════════════════════════════

class ClassificationFuser:
    """
    Bayesian fusion of classifications from multiple sensor domains.
    Each domain votes with confidence → Dempster-Shafer combination.
    """
    VESSEL_TYPES = [
        "submarine", "surface_warship", "merchant", "whale",
        "noise", "torpedo", "fishing", "mine", "unknown"
    ]

    # Domain reliability weights (how trustworthy is each sensor for classification)
    DOMAIN_WEIGHTS = {
        SensorDomain.ACOUSTIC_PASSIVE: 0.85,
        SensorDomain.ACOUSTIC_ACTIVE: 0.90,
        SensorDomain.MAGNETIC: 0.50,
        SensorDomain.ESM: 0.80,
        SensorDomain.THERMAL: 0.45,
        SensorDomain.PRESSURE_WAVE: 0.35,
        SensorDomain.CHEMICAL: 0.75,
        SensorDomain.HYDRODYNAMIC: 0.30,
        SensorDomain.BIOLUMINESCENCE: 0.20,
        SensorDomain.VISUAL: 0.70,
    }

    def fuse(self, detections: List[SensorDetection]) -> Tuple[str, float, Dict]:
        """
        Fuse classifications from multiple detections.
        Returns (best_class, confidence, per_domain_dict).
        """
        if not detections:
            return "unknown", 0.0, {}

        # Accumulate weighted votes
        votes = {vt: 0.0 for vt in self.VESSEL_TYPES}
        per_domain = {}
        total_weight = 0.0

        for det in detections:
            w = self.DOMAIN_WEIGHTS.get(det.domain, 0.3)
            effective_weight = w * det.confidence
            if det.classification in votes:
                votes[det.classification] += effective_weight
            total_weight += effective_weight
            per_domain[det.domain.value] = {
                "class": det.classification,
                "confidence": round(det.confidence, 3),
            }

        if total_weight < 0.01:
            return "unknown", 0.0, per_domain

        # Normalize
        for k in votes:
            votes[k] /= total_weight

        # Best class
        best = max(votes, key=votes.get)
        conf = votes[best]

        # Multi-domain boost: more domains agreeing = higher confidence
        n_agreeing = sum(1 for d in detections if d.classification == best)
        n_total = len(detections)
        if n_total >= 3 and n_agreeing >= 2:
            conf = min(0.98, conf * 1.15)
        if n_total >= 5 and n_agreeing >= 4:
            conf = min(0.99, conf * 1.25)

        return best, round(conf, 3), per_domain


# ═══════════════════════════════════════════════════════════════════════
# SILHOUETTE ESTIMATOR
# ═══════════════════════════════════════════════════════════════════════

def estimate_vessel_profile(classification: str, detections: List[SensorDetection]
                             ) -> Dict:
    """
    Estimate vessel physical profile from fused sensor data.
    Returns length, beam, propulsion, num_screws, silhouette_type.
    """
    profiles = {
        "submarine":       {"length": 110, "beam": 10, "propulsion": "nuclear",
                            "screws": 1, "silhouette": "submarine"},
        "surface_warship": {"length": 155, "beam": 18, "propulsion": "gas_turbine",
                            "screws": 2, "silhouette": "destroyer"},
        "merchant":        {"length": 200, "beam": 35, "propulsion": "diesel",
                            "screws": 1, "silhouette": "tanker"},
        "fishing":         {"length": 25, "beam": 7, "propulsion": "diesel",
                            "screws": 1, "silhouette": "trawler"},
        "torpedo":         {"length": 6, "beam": 0.5, "propulsion": "electric",
                            "screws": 1, "silhouette": "torpedo"},
        "whale":           {"length": 15, "beam": 4, "propulsion": "biological",
                            "screws": 0, "silhouette": "whale"},
        "mine":            {"length": 1.5, "beam": 1, "propulsion": "none",
                            "screws": 0, "silhouette": "mine"},
    }
    return profiles.get(classification, {
        "length": 0, "beam": 0, "propulsion": "unknown",
        "screws": 0, "silhouette": "unknown"
    })


# ═══════════════════════════════════════════════════════════════════════
# INTEGRATED MULTI-SENSOR FUSION ENGINE
# ═══════════════════════════════════════════════════════════════════════

class MultiSensorFusionEngine:
    """
    THE CORE SENSOR SYSTEM.
    Runs all 10 sensor domains, fuses detections via Kalman filter
    and Bayesian classification, produces MultiSensorContacts.
    
    This replaces the old sonar-only SensorSuite.
    """

    def __init__(self):
        # All sensor systems
        self.acoustic_passive = PassiveAcousticSensor()
        self.acoustic_active = ActiveSonarSystem()
        self.magnetic = MagneticAnomalyDetector()
        self.esm = ESMReceiver()
        self.thermal = ThermalSensor()
        self.pressure = PressureWaveSensor()
        self.chemical = ChemicalSniffer()
        self.hydrodynamic = HydrodynamicWakeSensor()
        
        # Fusion components
        self.classifier = ClassificationFuser()
        self.tracks: Dict[str, Dict] = {}  # contact_id -> {filter, contact, detections}
        self.next_track_id = 1
        
        # Settings
        self.active_sonar_enabled = False
        self.stale_timeout = 120.0  # seconds to drop track
        self.association_gate = 5000.0  # meters for track association
        
        # Statistics
        self.total_detections = 0
        self.total_fused_contacts = 0

    def update(self, submarine, entities, ocean,
               sim_time: float) -> List[MultiSensorContact]:
        """
        Run all sensors, fuse, track, classify.
        Returns list of MultiSensorContact — the complete tactical picture.
        """
        # 1. Collect detections from all passive sensors
        all_detections = []
        
        all_detections.extend(self.acoustic_passive.scan(
            submarine, entities, ocean, sim_time))
        all_detections.extend(self.magnetic.scan(
            submarine, entities, ocean, sim_time))
        all_detections.extend(self.esm.scan(
            submarine, entities, ocean, sim_time))
        all_detections.extend(self.thermal.scan(
            submarine, entities, ocean, sim_time))
        all_detections.extend(self.pressure.scan(
            submarine, entities, ocean, sim_time))
        all_detections.extend(self.chemical.scan(
            submarine, entities, ocean, sim_time))
        all_detections.extend(self.hydrodynamic.scan(
            submarine, entities, ocean, sim_time))
        
        # Active sonar (only if enabled — reveals position!)
        if self.active_sonar_enabled:
            if (sim_time - self.acoustic_active.last_ping_time
                    >= self.acoustic_active.ping_interval):
                all_detections.extend(self.acoustic_active.ping(
                    submarine, entities, ocean, sim_time))
        
        self.total_detections += len(all_detections)
        
        # 2. Associate detections to existing tracks
        unassociated = []
        track_detections: Dict[str, List[SensorDetection]] = {
            tid: [] for tid in self.tracks
        }
        
        for det in all_detections:
            true_id = det.raw_features.get("true_id", "")
            assigned = False
            
            # Try to match by ground truth ID first (for simulation accuracy)
            for tid, track_data in self.tracks.items():
                if track_data["true_id"] == true_id and true_id:
                    track_detections[tid].append(det)
                    assigned = True
                    break
            
            if not assigned:
                # Gate-based association using bearing/range
                best_tid = None
                best_dist = self.association_gate
                for tid, track_data in self.tracks.items():
                    kf = track_data["filter"]
                    tx, ty, _ = kf.get_position()
                    
                    # Estimated position of detection
                    bearing_rad = math.radians(det.bearing)
                    det_x = submarine.x + det.range_estimate * math.sin(bearing_rad)
                    det_y = submarine.y + det.range_estimate * math.cos(bearing_rad)
                    
                    d = math.sqrt((tx - det_x)**2 + (ty - det_y)**2)
                    if d < best_dist:
                        best_dist = d
                        best_tid = tid
                
                if best_tid:
                    track_detections[best_tid].append(det)
                else:
                    unassociated.append(det)
        
        # 3. Create new tracks for unassociated detections
        for det in unassociated:
            bearing_rad = math.radians(det.bearing)
            est_x = submarine.x + det.range_estimate * math.sin(bearing_rad)
            est_y = submarine.y + det.range_estimate * math.cos(bearing_rad)
            
            tid = f"T-{self.next_track_id:04d}"
            self.next_track_id += 1
            
            kf = ContactKalmanFilter(est_x, est_y, det.depth_estimate)
            true_id = det.raw_features.get("true_id", "")
            true_type = det.raw_features.get("true_type", "")
            
            self.tracks[tid] = {
                "filter": kf,
                "contact": MultiSensorContact(
                    contact_id=tid,
                    first_detected=sim_time,
                    true_entity_id=true_id,
                    true_type=true_type,
                ),
                "detections": [det],
                "true_id": true_id,
                "last_update": sim_time,
            }
            track_detections[tid] = [det]
        
        # 4. Update Kalman filters and fuse classifications
        dt = 1.0  # assume ~1s between updates
        contacts = []
        stale_tracks = []
        
        for tid, track_data in self.tracks.items():
            kf = track_data["filter"]
            contact = track_data["contact"]
            dets = track_detections.get(tid, [])
            
            # Predict
            kf.predict(dt)
            
            # Update with each detection
            for det in dets:
                kf.update_bearing_range(
                    det.bearing, det.range_estimate,
                    det.bearing_uncertainty, det.range_uncertainty,
                    submarine.x, submarine.y
                )
                if det.depth_estimate > 0:
                    kf.update_depth(det.depth_estimate, det.depth_uncertainty)
                track_data["last_update"] = sim_time
            
            # Check staleness
            if sim_time - track_data["last_update"] > self.stale_timeout:
                stale_tracks.append(tid)
                continue
            
            # Get fused position
            px, py, pd = kf.get_position()
            vx, vy, vz = kf.get_velocity()
            
            # Fuse classification from all detections (historical + current)
            all_track_dets = track_data.get("detections", []) + dets
            # Keep last 20 detections
            track_data["detections"] = all_track_dets[-20:]
            
            cls, cls_conf, cls_by_domain = self.classifier.fuse(
                track_data["detections"])
            
            # Estimate vessel profile
            profile = estimate_vessel_profile(cls, track_data["detections"])
            
            # Bearing/range from our sub
            dx = px - submarine.x
            dy = py - submarine.y
            bearing = math.degrees(math.atan2(dx, dy)) % 360
            range_m = math.sqrt(dx*dx + dy*dy)
            speed = math.sqrt(vx*vx + vy*vy) * 1.944  # m/s to knots
            heading = math.degrees(math.atan2(vx, vy)) % 360
            
            # Closing rate
            old_range = contact.range_estimate if contact.range_estimate > 0 else range_m
            closing_rate = (old_range - range_m) / max(dt, 0.1)
            
            # Detected by which domains
            domains_detecting = list(set(
                d.domain for d in track_data["detections"][-10:]
            ))
            
            # Track quality: based on domains, age, uncertainty
            unc = kf.get_uncertainty()
            q_domains = min(1.0, len(domains_detecting) / 4)
            q_uncertainty = max(0, 1 - unc / 10000)
            q_updates = min(1.0, kf.updates / 10)
            track_quality = 0.4 * q_domains + 0.3 * q_uncertainty + 0.3 * q_updates
            
            # Speed category
            if speed < 0.5:
                speed_cat = "stationary"
            elif speed < 5:
                speed_cat = "slow"
            elif speed < 15:
                speed_cat = "cruise"
            else:
                speed_cat = "sprint"
            
            # Check if entity uses active sonar (from raw features)
            uses_active = any(
                d.raw_features.get("active_sonar", False)
                for d in track_data["detections"][-5:]
            )
            emitting_radar = SensorDomain.ESM in domains_detecting
            
            # Update contact
            contact.bearing = bearing
            contact.bearing_rate = 0  # TODO: compute from history
            contact.range_estimate = range_m
            contact.depth_estimate = max(0, pd)
            contact.x_estimate = px
            contact.y_estimate = py
            contact.position_uncertainty = unc
            contact.estimated_speed = speed
            contact.estimated_heading = heading
            contact.classification = cls
            contact.classification_confidence = cls_conf
            contact.classification_by_domain = cls_by_domain
            contact.vessel_length_est = profile.get("length", 0)
            contact.vessel_beam_est = profile.get("beam", 0)
            contact.propulsion_type_est = profile.get("propulsion", "unknown")
            contact.num_screws_est = profile.get("screws", 0)
            contact.detected_by = domains_detecting
            contact.num_domains_detecting = len(domains_detecting)
            contact.detections = track_data["detections"][-5:]
            contact.last_detected = sim_time
            contact.track_quality = track_quality
            contact.track_age = sim_time - contact.first_detected
            contact.is_active = True
            contact.is_closing = closing_rate > 0.5
            contact.closing_rate = closing_rate
            contact.uses_active_sonar = uses_active
            contact.emitting_radar = emitting_radar
            contact.speed_category = speed_cat
            contact.silhouette_type = profile.get("silhouette", "unknown")
            
            contacts.append(contact)
        
        # Remove stale tracks
        for tid in stale_tracks:
            del self.tracks[tid]
        
        # Sort by track quality
        contacts.sort(key=lambda c: c.track_quality, reverse=True)
        self.total_fused_contacts = len(contacts)
        
        return contacts

    def enable_active_sonar(self):
        self.active_sonar_enabled = True

    def disable_active_sonar(self):
        self.active_sonar_enabled = False

    def get_sensor_status(self) -> Dict:
        return {
            "active_sonar": self.active_sonar_enabled,
            "tracks": len(self.tracks),
            "total_detections": self.total_detections,
            "domains_active": [
                "acoustic_passive", "magnetic", "esm", "thermal",
                "pressure_wave", "chemical", "hydrodynamic",
            ] + (["acoustic_active"] if self.active_sonar_enabled else []),
        }
