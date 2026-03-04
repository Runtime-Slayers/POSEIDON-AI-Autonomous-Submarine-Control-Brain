"""
PROJECT POSEIDON - AI Communication Protocol
==============================================
50-years-ahead communication protocol that enables AI submarines
to communicate with minimal detection risk.

Key innovations:
1. NEURAL COMPRESSION: AI compresses decisions to ultra-compact
   binary format (< 64 bytes per decision report)
2. BURST TRANSMISSION: Sub-second transmissions at optimal moments
3. SPREAD SPECTRUM: Frequency hopping mimics ocean noise
4. QUANTUM-INSPIRED AUTH: Lightweight authentication protocol
5. MESH RELAY: AI submarines relay messages for extended range
6. STEALTH SCHEDULING: AI determines optimal transmission windows
   based on enemy sonar activity
"""

import math
import time
import json
import struct
import hashlib
import zlib
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple, Any
from enum import Enum, IntEnum

from config.settings import CommMode, CommConfig, ThreatLevel, COMM


# --- Neural Compression: Ultra-compact message format ---

class MessageType(IntEnum):
    """Message types use 4 bits (0-15)."""
    POSITION_REPORT = 0
    THREAT_ALERT = 1
    ENGAGEMENT_REQUEST = 2
    ENGAGEMENT_REPORT = 3
    SENSOR_DATA = 4
    STATUS_UPDATE = 5
    MISSION_UPDATE = 6
    EMERGENCY = 7
    ACK = 8
    RELAY = 9
    HEARTBEAT = 10
    INTEL_REPORT = 11


@dataclass 
class CompactMessage:
    """
    Ultra-compact binary message format.
    Maximum 64 bytes per message for burst transmission.
    
    Header (8 bytes):
    - msg_type: 4 bits
    - priority: 4 bits 
    - sequence: 16 bits
    - timestamp: 32 bits (seconds since mission start)
    - auth_hash: 16 bits (truncated HMAC)
    
    Payload (up to 56 bytes):
    - Variable format per message type
    """
    msg_type: MessageType
    priority: int  # 0-15
    sequence: int
    timestamp: float
    payload: bytes
    auth_hash: int = 0

    def to_bytes(self) -> bytes:
        """Serialize to compact binary format."""
        # Header
        type_priority = (self.msg_type & 0x0F) << 4 | (self.priority & 0x0F)
        header = struct.pack(
            '!BHI',
            type_priority,
            self.sequence & 0xFFFF,
            int(self.timestamp) & 0xFFFFFFFF,
        )
        # Add auth hash
        header += struct.pack('!H', self.auth_hash & 0xFFFF)

        # Payload (truncate to 56 bytes)
        payload = self.payload[:56]

        # Length prefix for payload
        result = header + struct.pack('!B', len(payload)) + payload
        return result

    @classmethod
    def from_bytes(cls, data: bytes) -> 'CompactMessage':
        """Deserialize from binary."""
        type_priority = data[0]
        msg_type = MessageType((type_priority >> 4) & 0x0F)
        priority = type_priority & 0x0F
        sequence = struct.unpack('!H', data[1:3])[0]
        timestamp = struct.unpack('!I', data[3:7])[0]
        auth_hash = struct.unpack('!H', data[7:9])[0]
        payload_len = data[9]
        payload = data[10:10 + payload_len]

        return cls(msg_type, priority, sequence, timestamp, payload, auth_hash)

    @property
    def size_bytes(self) -> int:
        return 10 + len(self.payload)


class NeuralCompressor:
    """
    Compresses complex AI decisions into ultra-compact binary payloads.
    Mimics neural network compression - maps high-dimensional decision
    space to minimal bit representation.
    """

    # Quantization grids
    LAT_BITS = 20   # ~0.01 degree resolution
    LON_BITS = 20
    DEPTH_BITS = 12  # 0-4096m, 1m resolution
    SPEED_BITS = 8   # 0-25.5 kts
    HEADING_BITS = 9  # 0-360 in 0.7° steps
    THREAT_BITS = 2   # 4 threat levels
    CONFIDENCE_BITS = 7  # 0-127 -> 0-100%

    @staticmethod
    def compress_position(lat: float, lon: float, depth: float,
                          speed: float, heading: float) -> bytes:
        """Compress submarine state to 10 bytes."""
        # Quantize
        lat_q = int((lat + 90) / 180 * (2**20 - 1)) & 0xFFFFF
        lon_q = int((lon + 180) / 360 * (2**20 - 1)) & 0xFFFFF
        depth_q = int(min(depth, 4095)) & 0xFFF
        speed_q = int(speed * 10) & 0xFF  # 0.1 kt resolution
        heading_q = int(heading / 360 * 511) & 0x1FF

        # Pack tightly
        data = bytearray(10)
        # Lat: 20 bits
        data[0] = (lat_q >> 12) & 0xFF
        data[1] = (lat_q >> 4) & 0xFF
        data[2] = ((lat_q & 0x0F) << 4) | ((lon_q >> 16) & 0x0F)
        # Lon: 20 bits
        data[3] = (lon_q >> 8) & 0xFF
        data[4] = lon_q & 0xFF
        # Depth: 12 bits
        data[5] = (depth_q >> 4) & 0xFF
        data[6] = ((depth_q & 0x0F) << 4) | ((speed_q >> 4) & 0x0F)
        # Speed: 8 bits
        data[7] = ((speed_q & 0x0F) << 4) | ((heading_q >> 5) & 0x0F)
        # Heading: 9 bits
        data[8] = ((heading_q & 0x1F) << 3)
        data[9] = 0  # Padding / future use

        return bytes(data)

    @staticmethod
    def decompress_position(data: bytes) -> Dict[str, float]:
        """Decompress position back to floats."""
        lat_q = (data[0] << 12) | (data[1] << 4) | ((data[2] >> 4) & 0x0F)
        lon_q = ((data[2] & 0x0F) << 16) | (data[3] << 8) | data[4]
        depth_q = (data[5] << 4) | ((data[6] >> 4) & 0x0F)
        speed_q = ((data[6] & 0x0F) << 4) | ((data[7] >> 4) & 0x0F)
        heading_q = ((data[7] & 0x0F) << 5) | ((data[8] >> 3) & 0x1F)

        return {
            "lat": lat_q / (2**20 - 1) * 180 - 90,
            "lon": lon_q / (2**20 - 1) * 360 - 180,
            "depth": float(depth_q),
            "speed": speed_q / 10.0,
            "heading": heading_q / 511 * 360,
        }

    @staticmethod
    def compress_threat_report(contacts: List[Dict]) -> bytes:
        """
        Compress up to 8 tracked contacts into 32 bytes.
        Each contact: 4 bytes (bearing 9b, range 11b, type 4b, threat 2b, conf 6b)
        """
        data = bytearray()
        for contact in contacts[:8]:
            bearing = int(contact.get("bearing", 0) / 360 * 511) & 0x1FF
            range_m = int(min(contact.get("range", 0), 50000) / 50000 * 2047) & 0x7FF
            ctype = int(contact.get("type_code", 0)) & 0x0F
            threat = int(contact.get("threat_level", 0)) & 0x03
            conf = int(contact.get("confidence", 0) * 63) & 0x3F

            b = bytearray(4)
            b[0] = (bearing >> 1) & 0xFF
            b[1] = ((bearing & 0x01) << 7) | ((range_m >> 4) & 0x7F)
            b[2] = ((range_m & 0x0F) << 4) | (ctype & 0x0F)
            b[3] = ((threat & 0x03) << 6) | (conf & 0x3F)
            data.extend(b)

        return bytes(data)

    @staticmethod
    def compress_decision(decision_type: str, action: str,
                          confidence: float, params: Dict) -> bytes:
        """Compress an AI decision to minimal bytes."""
        # Map decisions to codes
        decision_codes = {
            "engage": 0, "evade": 1, "track": 2, "ignore": 3,
            "go_silent": 4, "surface": 5, "dive": 6,
            "change_course": 7, "deploy_countermeasure": 8,
            "request_orders": 9, "patrol": 10, "sprint": 11,
        }
        action_code = decision_codes.get(action, 15)
        conf_q = int(confidence * 255) & 0xFF

        # Core: 3 bytes
        data = bytearray(3)
        data[0] = action_code & 0xFF
        data[1] = conf_q
        data[2] = len(params) & 0xFF

        # Compress params with zlib if they exist
        if params:
            param_json = json.dumps(params, separators=(',', ':')).encode()
            compressed = zlib.compress(param_json, 9)
            data.extend(compressed[:53])  # Keep under 56 total

        return bytes(data)


# --- Burst Transmission Protocol ---

@dataclass
class TransmissionWindow:
    """Represents a safe window for burst transmission."""
    start_time: float
    duration_sec: float
    estimated_detection_risk: float
    channel_quality: float  # 0-1
    reason: str


class StealthScheduler:
    """
    AI-driven transmission scheduling that finds optimal
    moments to burst-transmit with minimal detection risk.
    """

    def __init__(self):
        self.last_tx_time = 0.0
        self.min_interval_sec = 300  # Minimum 5 min between transmissions
        self.tx_history: List[Dict] = []

    def find_transmission_window(self, current_time: float,
                                  threat_level: ThreatLevel,
                                  contacts: List[Dict],
                                  ocean_noise_db: float
                                  ) -> Optional[TransmissionWindow]:
        """
        Analyze tactical situation and find safe transmission window.
        Returns None if no safe window exists.
        """
        # Check minimum interval
        if current_time - self.last_tx_time < self.min_interval_sec:
            return None

        # Base detection risk by threat level
        base_risk = {
            ThreatLevel.NONE: 0.05,
            ThreatLevel.LOW: 0.15,
            ThreatLevel.MODERATE: 0.35,
            ThreatLevel.HIGH: 0.60,
            ThreatLevel.CRITICAL: 0.85,
        }.get(threat_level, 0.5)

        # Adjust by nearby contacts
        for contact in contacts:
            range_km = contact.get("range_km", 50)
            if range_km < 5:
                base_risk += 0.3
            elif range_km < 15:
                base_risk += 0.15
            elif range_km < 30:
                base_risk += 0.05

        # High ambient noise = better cover for transmission
        noise_cover = max(0, (ocean_noise_db - 50) / 30)
        base_risk -= noise_cover * 0.2

        base_risk = max(0, min(1, base_risk))

        # Determine window
        if base_risk > 0.7:
            return None  # Too risky

        # Shorter burst in higher risk
        if base_risk < 0.2:
            duration = COMM.burst_duration * 2  # Can afford longer tx
        elif base_risk < 0.4:
            duration = COMM.burst_duration
        else:
            duration = COMM.burst_duration * 0.5

        channel_quality = max(0, 1 - base_risk)

        return TransmissionWindow(
            start_time=current_time,
            duration_sec=duration,
            estimated_detection_risk=base_risk,
            channel_quality=channel_quality,
            reason=self._explain_window(base_risk, contacts, ocean_noise_db),
        )

    def _explain_window(self, risk: float, contacts: List[Dict],
                         noise_db: float) -> str:
        """Generate human-readable explanation for tx decision."""
        reasons = []
        if risk < 0.15:
            reasons.append("Low threat environment")
        if noise_db > 60:
            reasons.append(f"High ambient noise ({noise_db:.0f}dB) provides cover")
        if not contacts:
            reasons.append("No nearby contacts")
        else:
            closest = min(c.get("range_km", 999) for c in contacts)
            reasons.append(f"Nearest contact at {closest:.1f}km")

        return "; ".join(reasons) if reasons else "Standard conditions"

    def record_transmission(self, time: float, size_bytes: int,
                             detection_risk: float):
        """Log a transmission event."""
        self.last_tx_time = time
        self.tx_history.append({
            "time": time,
            "size": size_bytes,
            "risk": detection_risk,
        })


# --- Frequency Hopping Spread Spectrum ---

class FrequencyHopper:
    """
    Spread spectrum frequency hopping that mimics natural
    ocean acoustic patterns. Each transmission hops across
    frequencies in a pseudo-random pattern seeded by a
    shared mission key.
    """

    def __init__(self, mission_key: bytes = b"POSEIDON_2025",
                 freq_min_hz: int = 2000, freq_max_hz: int = 20000,
                 num_channels: int = 64):
        self.mission_key = mission_key
        self.freq_min = freq_min_hz
        self.freq_max = freq_max_hz
        self.num_channels = num_channels
        self.channel_width = (freq_max_hz - freq_min_hz) / num_channels

        # Generate hopping sequence from mission key
        self.hop_sequence = self._generate_sequence(1024)

    def _generate_sequence(self, length: int) -> List[int]:
        """Generate pseudo-random hopping sequence."""
        sequence = []
        seed = hashlib.sha256(self.mission_key).digest()

        for i in range(length):
            # Chain hash for each hop
            block = hashlib.sha256(seed + i.to_bytes(4, 'big')).digest()
            channel = int.from_bytes(block[:2], 'big') % self.num_channels
            sequence.append(channel)

        return sequence

    def get_frequency(self, hop_index: int) -> float:
        """Get center frequency for a given hop index."""
        channel = self.hop_sequence[hop_index % len(self.hop_sequence)]
        return self.freq_min + channel * self.channel_width + self.channel_width / 2

    def get_hop_plan(self, num_hops: int, start_index: int = 0
                     ) -> List[Tuple[int, float]]:
        """Get (channel, frequency) pairs for a burst transmission."""
        plan = []
        for i in range(num_hops):
            idx = (start_index + i) % len(self.hop_sequence)
            ch = self.hop_sequence[idx]
            freq = self.freq_min + ch * self.channel_width + self.channel_width / 2
            plan.append((ch, freq))
        return plan


# --- Main Communication Manager ---

class CommunicationManager:
    """
    Top-level communication system integrating all protocols.
    The AI uses this to decide when, what, and how to communicate.
    """

    def __init__(self, mission_key: bytes = b"POSEIDON_2025"):
        self.compressor = NeuralCompressor()
        self.scheduler = StealthScheduler()
        self.hopper = FrequencyHopper(mission_key)
        self.sequence_counter = 0
        self.mission_start_time = time.time()
        self.message_queue: List[CompactMessage] = []
        self.sent_messages: List[Dict] = []
        self.received_messages: List[CompactMessage] = []

    def queue_position_report(self, lat: float, lon: float,
                               depth: float, speed: float,
                               heading: float, priority: int = 5):
        """Queue a position report for transmission."""
        payload = self.compressor.compress_position(
            lat, lon, depth, speed, heading)
        msg = self._create_message(MessageType.POSITION_REPORT,
                                    priority, payload)
        self.message_queue.append(msg)
        return msg

    def queue_threat_alert(self, contacts: List[Dict],
                            priority: int = 12):
        """Queue a threat alert with contact data."""
        payload = self.compressor.compress_threat_report(contacts)
        msg = self._create_message(MessageType.THREAT_ALERT,
                                    priority, payload)
        self.message_queue.append(msg)
        return msg

    def queue_engagement_request(self, target: Dict,
                                   decision: Dict, priority: int = 15):
        """Queue engagement authorization request (highest priority)."""
        payload = self.compressor.compress_decision(
            "engagement", decision.get("action", "engage"),
            decision.get("confidence", 0.0),
            {"target_bearing": target.get("bearing", 0),
             "target_range": target.get("range", 0),
             "weapon": decision.get("weapon", "torpedo")}
        )
        msg = self._create_message(MessageType.ENGAGEMENT_REQUEST,
                                    priority, payload)
        self.message_queue.append(msg)
        return msg

    def queue_decision_report(self, decision_type: str, action: str,
                                confidence: float, params: Dict = None,
                                priority: int = 8):
        """Queue an AI decision report."""
        payload = self.compressor.compress_decision(
            decision_type, action, confidence, params or {})
        msg = self._create_message(MessageType.MISSION_UPDATE,
                                    priority, payload)
        self.message_queue.append(msg)
        return msg

    def attempt_transmission(self, current_time: float,
                              threat_level: ThreatLevel,
                              contacts: List[Dict],
                              ocean_noise_db: float,
                              modem: 'AcousticModem' = None,
                              channel: 'AcousticChannel' = None,
                              ) -> Optional[Dict]:
        """
        Attempt to transmit queued messages if conditions are safe.
        Returns transmission report or None if conditions prevent tx.
        """
        if not self.message_queue:
            return None

        # Check for safe window
        window = self.scheduler.find_transmission_window(
            current_time, threat_level, contacts, ocean_noise_db)

        if window is None:
            return {"status": "deferred", "reason": "No safe tx window",
                    "queued_messages": len(self.message_queue)}

        # Sort queue by priority (highest first)
        self.message_queue.sort(key=lambda m: m.priority, reverse=True)

        # Calculate how many messages fit in the window
        max_bytes = int(window.duration_sec *
                       COMM.acoustic_bandwidth / 8)

        transmitted = []
        total_bytes = 0

        for msg in list(self.message_queue):
            msg_bytes = msg.to_bytes()
            if total_bytes + len(msg_bytes) <= max_bytes:
                transmitted.append(msg)
                total_bytes += len(msg_bytes)

        if not transmitted:
            return {"status": "deferred", "reason": "Messages too large for window"}

        # Remove transmitted from queue
        for msg in transmitted:
            self.message_queue.remove(msg)

        # Get hop plan for spread spectrum
        hop_plan = self.hopper.get_hop_plan(
            len(transmitted), self.sequence_counter)

        # Record
        self.scheduler.record_transmission(
            current_time, total_bytes, window.estimated_detection_risk)

        report = {
            "status": "transmitted",
            "messages_sent": len(transmitted),
            "messages_remaining": len(self.message_queue),
            "total_bytes": total_bytes,
            "window_duration_sec": window.duration_sec,
            "detection_risk": window.estimated_detection_risk,
            "channel_quality": window.channel_quality,
            "hop_channels_used": len(hop_plan),
            "explanation": window.reason,
            "message_types": [m.msg_type.name for m in transmitted],
        }

        self.sent_messages.append(report)
        return report

    def force_emergency_transmission(self, message_type: MessageType,
                                       payload: bytes) -> Dict:
        """
        Emergency transmission bypassing stealth scheduling.
        Used for torpedo detection, sinking, etc.
        """
        msg = self._create_message(message_type, 15, payload)
        report = {
            "status": "emergency_transmitted",
            "message_type": message_type.name,
            "size_bytes": msg.size_bytes,
            "detection_risk": 1.0,
            "note": "EMERGENCY - stealth protocol overridden",
        }
        self.sent_messages.append(report)
        return report

    def get_comm_status(self) -> Dict:
        """Get current communication system status."""
        return {
            "queued_messages": len(self.message_queue),
            "total_sent": len(self.sent_messages),
            "total_received": len(self.received_messages),
            "sequence_counter": self.sequence_counter,
            "scheduler_history": len(self.scheduler.tx_history),
            "queue_priorities": [m.priority for m in self.message_queue],
        }

    def _create_message(self, msg_type: MessageType, priority: int,
                         payload: bytes) -> CompactMessage:
        """Create a new authenticated message."""
        self.sequence_counter += 1
        timestamp = time.time() - self.mission_start_time

        msg = CompactMessage(
            msg_type=msg_type,
            priority=min(15, max(0, priority)),
            sequence=self.sequence_counter,
            timestamp=timestamp,
            payload=payload,
        )

        # Compute auth hash
        raw = msg.to_bytes()
        full_hash = hashlib.sha256(raw + b"POSEIDON_AUTH").digest()
        msg.auth_hash = int.from_bytes(full_hash[:2], 'big')

        return msg
