"""
PROJECT POSEIDON - Sensor Systems
==================================
Simulates the AI submarine's sensor suite:
- Passive sonar (primary: listens for contacts)
- Active sonar (reveals position but gets precise data)
- Sensor fusion and contact tracking
"""

import math
import random
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from config.settings import OCEAN, SUBMARINE, AI, ContactType


@dataclass
class SonarContact:
    """A detected contact from sonar processing."""
    contact_id: str = ""
    bearing: float = 0.0          # degrees from submarine
    bearing_rate: float = 0.0     # degrees/second (indicates passing)
    estimated_range: float = 0.0  # meters (rough for passive)
    estimated_depth: float = 0.0  # meters
    signal_strength: float = 0.0  # dB (received level)
    snr: float = 0.0              # signal-to-noise ratio in dB
    frequency: float = 0.0        # dominant frequency Hz
    classification: str = "unknown"
    confidence: float = 0.0       # 0-1 classification confidence
    entity_type: ContactType = ContactType.UNKNOWN

    # Tracking
    first_detected: float = 0.0   # sim time
    last_detected: float = 0.0    # sim time
    bearing_history: List[float] = field(default_factory=list)
    range_history: List[float] = field(default_factory=list)
    estimated_speed: float = 0.0
    estimated_heading: float = 0.0
    track_quality: float = 0.0    # 0-1

    # Source entity ID (for ground truth scoring)
    true_entity_id: str = ""
    true_type: str = ""

    def to_dict(self) -> Dict:
        return {
            "id": self.contact_id,
            "bearing": round(self.bearing, 1),
            "bearing_rate": round(self.bearing_rate, 4),
            "range": round(self.estimated_range, 0),
            "depth": round(self.estimated_depth, 0),
            "signal_db": round(self.signal_strength, 1),
            "snr": round(self.snr, 1),
            "frequency": round(self.frequency, 1),
            "classification": self.classification,
            "confidence": round(self.confidence, 3),
            "speed_est": round(self.estimated_speed, 1),
            "heading_est": round(self.estimated_heading, 1),
            "track_quality": round(self.track_quality, 2),
        }


class PassiveSonar:
    """
    Passive sonar array simulation.
    Listens for acoustic emissions from contacts.
    Does NOT reveal own position.
    """

    def __init__(self, specs=SUBMARINE):
        self.max_range = specs.passive_sonar_range
        self.num_beams = 360           # 1-degree resolution
        self.integration_time = 10.0   # seconds
        self.min_snr = 3.0             # dB minimum for detection
        self.array_gain = 25.0         # dB processing gain
        self.bearing_accuracy = 1.0    # degrees RMS error

    def scan(self, submarine, entities, ocean, sim_time) -> List[SonarContact]:
        """
        Process all entities and detect those above SNR threshold.
        Returns list of sonar contacts.
        """
        contacts = []

        ambient_noise = ocean.get_ambient_noise(submarine.x, submarine.y)
        own_noise = submarine.get_noise_level()

        # Total noise floor
        noise_floor = 10 * math.log10(
            10**(ambient_noise/10) + 10**(own_noise/10)
        )

        for entity in entities:
            if not entity.is_active:
                continue

            # Compute received signal level
            distance = submarine.distance_to_entity(entity)
            if distance < 1.0 or distance > self.max_range:
                continue

            # Transmission loss
            tl = ocean.compute_transmission_loss(
                entity.x, entity.y, entity.depth,
                submarine.x, submarine.y, submarine.depth,
                frequency=entity.acoustic_frequency
            )

            # Received level = source level - transmission loss
            received_level = entity.noise_level - tl

            # SNR = received level - noise floor + array gain
            snr = received_level - noise_floor + self.array_gain

            if snr >= self.min_snr:
                # Detection! Create contact
                bearing = submarine.bearing_to_entity(entity)
                bearing += random.gauss(0, self.bearing_accuracy)
                bearing = bearing % 360

                # Range estimation (very rough for passive)
                range_estimate = distance * random.uniform(0.6, 1.5)

                # Depth estimation
                depth_estimate = entity.depth + random.gauss(0, 50)

                contact = SonarContact(
                    contact_id=f"S-{entity.id}",
                    bearing=bearing,
                    estimated_range=range_estimate,
                    estimated_depth=max(0, depth_estimate),
                    signal_strength=received_level,
                    snr=snr,
                    frequency=entity.acoustic_frequency + random.gauss(0, 5),
                    first_detected=sim_time,
                    last_detected=sim_time,
                    true_entity_id=entity.id,
                    true_type=entity.entity_type.value,
                )
                contacts.append(contact)

        return contacts


class ActiveSonar:
    """
    Active sonar - emits a ping and listens for echoes.
    Gives precise range and bearing BUT reveals submarine position.
    """

    def __init__(self, specs=SUBMARINE):
        self.max_range = specs.active_sonar_range
        self.source_level = specs.active_sonar_power  # dB
        self.ping_frequency = 5000.0       # Hz
        self.pulse_length = 0.1            # seconds
        self.bearing_accuracy = 0.5        # degrees
        self.range_accuracy = 50.0         # meters
        self.is_active = False
        self.last_ping_time = -999.0
        self.ping_interval = 30.0          # seconds between pings

    def ping(self, submarine, entities, ocean, sim_time) -> List[SonarContact]:
        """
        Emit active sonar ping and process echoes.
        WARNING: This reveals the submarine's position!
        """
        self.is_active = True
        self.last_ping_time = sim_time

        contacts = []

        for entity in entities:
            if not entity.is_active:
                continue

            distance = submarine.distance_to_entity(entity)
            if distance > self.max_range:
                continue

            # Two-way transmission loss
            tl_out = ocean.compute_transmission_loss(
                submarine.x, submarine.y, submarine.depth,
                entity.x, entity.y, entity.depth,
                frequency=self.ping_frequency
            )
            tl_back = tl_out  # symmetric approximation

            # Target strength (depends on entity size)
            target_strength = self._get_target_strength(entity)

            # Echo level = SL - 2*TL + TS
            echo_level = self.source_level - tl_out - tl_back + target_strength

            # Noise
            ambient = ocean.get_ambient_noise(submarine.x, submarine.y)
            snr = echo_level - ambient

            if snr > 5.0:  # detection threshold
                bearing = submarine.bearing_to_entity(entity)
                bearing += random.gauss(0, self.bearing_accuracy)

                range_est = distance + random.gauss(0, self.range_accuracy)

                contact = SonarContact(
                    contact_id=f"A-{entity.id}",
                    bearing=bearing % 360,
                    estimated_range=max(0, range_est),
                    estimated_depth=entity.depth + random.gauss(0, 20),
                    signal_strength=echo_level,
                    snr=snr,
                    frequency=self.ping_frequency,
                    first_detected=sim_time,
                    last_detected=sim_time,
                    true_entity_id=entity.id,
                    true_type=entity.entity_type.value,
                )
                contacts.append(contact)

        return contacts

    def _get_target_strength(self, entity) -> float:
        """Estimate target strength in dB based on entity type."""
        ts_map = {
            ContactType.SURFACE_WARSHIP: 25.0,
            ContactType.MERCHANT: 20.0,
            ContactType.SUBMARINE: 15.0,
            ContactType.FISHING: 10.0,
            ContactType.WHALE: 8.0,
            ContactType.TORPEDO: 5.0,
            ContactType.MINE: 3.0,
            ContactType.UUV: 2.0,
        }
        return ts_map.get(entity.entity_type, 10.0)


class ContactTracker:
    """
    Maintains a track database of all contacts.
    Correlates new detections with existing tracks.
    Estimates contact motion parameters.
    """

    def __init__(self, max_contacts: int = AI.max_tracked_contacts):
        self.tracks: Dict[str, SonarContact] = {}
        self.max_contacts = max_contacts
        self.track_timeout = 120.0   # seconds before dropping track
        self.correlation_gate = 15.0  # degrees bearing gate for correlation

    def update(self, new_contacts: List[SonarContact],
               sim_time: float) -> List[SonarContact]:
        """
        Process new contacts and update track database.
        Returns updated list of all active tracks.
        """
        # Correlate new contacts with existing tracks
        for contact in new_contacts:
            matched = False
            for track_id, track in self.tracks.items():
                bearing_diff = abs(contact.bearing - track.bearing)
                if bearing_diff > 180:
                    bearing_diff = 360 - bearing_diff

                if bearing_diff < self.correlation_gate:
                    # Update existing track
                    old_bearing = track.bearing
                    dt = sim_time - track.last_detected
                    if dt > 0:
                        track.bearing_rate = (
                            (contact.bearing - old_bearing) / dt
                        )

                    track.bearing = contact.bearing
                    track.estimated_range = (
                        0.7 * track.estimated_range +
                        0.3 * contact.estimated_range
                    )
                    track.estimated_depth = (
                        0.7 * track.estimated_depth +
                        0.3 * contact.estimated_depth
                    )
                    track.signal_strength = contact.signal_strength
                    track.snr = contact.snr
                    track.frequency = contact.frequency
                    track.last_detected = sim_time
                    track.bearing_history.append(contact.bearing)
                    track.range_history.append(contact.estimated_range)
                    track.true_entity_id = contact.true_entity_id
                    track.true_type = contact.true_type

                    # Track quality improves with updates
                    track.track_quality = min(1.0,
                                              track.track_quality + 0.05)

                    # Estimate speed from range changes
                    if len(track.range_history) >= 3:
                        recent = track.range_history[-3:]
                        range_rate = (recent[-1] - recent[0]) / (dt * 3)
                        track.estimated_speed = abs(range_rate) * 1.944  # m/s to knots

                    matched = True
                    break

            if not matched and len(self.tracks) < self.max_contacts:
                # New track
                contact.first_detected = sim_time
                contact.last_detected = sim_time
                contact.track_quality = 0.2
                contact.bearing_history = [contact.bearing]
                contact.range_history = [contact.estimated_range]
                self.tracks[contact.contact_id] = contact

        # Prune stale tracks
        stale = [tid for tid, t in self.tracks.items()
                 if (sim_time - t.last_detected) > self.track_timeout]
        for tid in stale:
            del self.tracks[tid]

        # Decay track quality for tracks not updated this cycle
        for track in self.tracks.values():
            if track.last_detected < sim_time:
                track.track_quality *= 0.98

        return list(self.tracks.values())

    def get_tracks(self) -> List[SonarContact]:
        return list(self.tracks.values())

    def clear(self):
        self.tracks.clear()


class SensorSuite:
    """
    Integrated sensor suite managing all sensors and fusion.
    """

    def __init__(self):
        self.passive_sonar = PassiveSonar()
        self.active_sonar = ActiveSonar()
        self.contact_tracker = ContactTracker()
        self.active_sonar_enabled = False

    def update(self, submarine, entities, ocean,
               sim_time: float) -> List[SonarContact]:
        """
        Run all sensors and return fused contact list.
        """
        # Always run passive sonar
        passive_contacts = self.passive_sonar.scan(
            submarine, entities, ocean, sim_time
        )

        # Only run active if enabled (big stealth tradeoff)
        active_contacts = []
        if self.active_sonar_enabled:
            if (sim_time - self.active_sonar.last_ping_time
                    >= self.active_sonar.ping_interval):
                active_contacts = self.active_sonar.ping(
                    submarine, entities, ocean, sim_time
                )

        # Fuse all contacts
        all_contacts = passive_contacts + active_contacts

        # Update tracker
        tracks = self.contact_tracker.update(all_contacts, sim_time)

        return tracks

    def enable_active_sonar(self):
        self.active_sonar_enabled = True

    def disable_active_sonar(self):
        self.active_sonar_enabled = False
