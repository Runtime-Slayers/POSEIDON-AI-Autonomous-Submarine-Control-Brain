"""
PROJECT POSEIDON - Acoustic Modem Simulation
==============================================
Simulates underwater acoustic communication channel with
realistic physics:
- Multipath propagation and delay spread
- Doppler shift from platform motion
- Frequency-dependent absorption
- Ambient noise (sea state dependent)
- Bit error rate estimation

This enables testing the AI's ability to compress
and transmit critical decisions through extremely
bandwidth-limited channels.
"""

import math
import time
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from enum import Enum

from config.settings import CommConfig


class ChannelCondition(Enum):
    EXCELLENT = "excellent"   # Calm seas, short range
    GOOD = "good"             # Normal conditions
    MODERATE = "moderate"     # Some multipath
    POOR = "poor"             # Heavy seas, long range
    MARGINAL = "marginal"     # Near detection threshold


@dataclass
class AcousticChannel:
    """Models underwater acoustic channel characteristics."""
    range_km: float = 10.0      # Distance to receiver
    depth_m: float = 200.0      # Transmitter depth
    sea_state: int = 3          # 0-6 sea state
    water_temp_c: float = 10.0  # Water temperature
    salinity_ppt: float = 35.0  # Salinity

    @property
    def sound_speed(self) -> float:
        """Simplified Mackenzie equation for sound speed (m/s)."""
        T = self.water_temp_c
        D = self.depth_m
        S = self.salinity_ppt
        c = (1448.96 + 4.591 * T - 0.05304 * T**2
             + 0.0002374 * T**3
             + 1.340 * (S - 35)
             + 0.0163 * D
             + 1.675e-7 * D**2)
        return c

    @property
    def propagation_delay(self) -> float:
        """One-way propagation delay in seconds."""
        return (self.range_km * 1000) / self.sound_speed

    @property
    def absorption_db_per_km(self) -> float:
        """Thorp's equation for absorption at 10 kHz."""
        f_khz = 10.0  # Carrier frequency
        alpha = (0.11 * f_khz**2 / (1 + f_khz**2)
                 + 44 * f_khz**2 / (4100 + f_khz**2)
                 + 2.75e-4 * f_khz**2 + 0.003)
        return alpha

    @property
    def transmission_loss_db(self) -> float:
        """Total transmission loss."""
        r = self.range_km
        spreading = 15 * math.log10(max(r * 1000, 1))  # Practical spreading
        absorption = self.absorption_db_per_km * r
        return spreading + absorption

    @property
    def ambient_noise_db(self) -> float:
        """Ambient noise level based on sea state (dB re 1 μPa)."""
        base_noise = {0: 40, 1: 48, 2: 54, 3: 58, 4: 62, 5: 66, 6: 70}
        return base_noise.get(min(self.sea_state, 6), 58)

    @property
    def multipath_delay_spread_ms(self) -> float:
        """Estimated multipath delay spread in ms."""
        base = 5 + self.range_km * 2
        depth_factor = 1 + (self.depth_m / 1000) * 0.5
        return base * depth_factor

    @property
    def condition(self) -> ChannelCondition:
        """Assess overall channel condition."""
        snr_est = 170 - self.transmission_loss_db - self.ambient_noise_db
        if snr_est > 30:
            return ChannelCondition.EXCELLENT
        elif snr_est > 20:
            return ChannelCondition.GOOD
        elif snr_est > 12:
            return ChannelCondition.MODERATE
        elif snr_est > 5:
            return ChannelCondition.POOR
        else:
            return ChannelCondition.MARGINAL

    def estimate_ber(self, source_level_db: float = 170) -> float:
        """Estimate bit error rate for BPSK modulation."""
        snr_db = source_level_db - self.transmission_loss_db - self.ambient_noise_db
        snr_linear = 10 ** (snr_db / 10)
        # Q-function approximation for BPSK
        ber = 0.5 * math.erfc(math.sqrt(snr_linear))
        return max(ber, 1e-12)

    def estimate_max_bitrate(self) -> float:
        """Estimate maximum achievable bitrate (bps) using Shannon limit."""
        snr_db = 170 - self.transmission_loss_db - self.ambient_noise_db
        snr_linear = 10 ** (snr_db / 10)
        bandwidth_hz = CommConfig.ACOUSTIC_BANDWIDTH_BPS * 2  # Rough bandwidth
        capacity = bandwidth_hz * math.log2(1 + snr_linear)
        return min(capacity, 9600)  # Cap at 9600 bps


@dataclass
class AcousticModem:
    """
    Simulates an underwater acoustic modem with
    adaptive modulation and error correction.
    """
    source_level_db: float = 170.0
    max_power_watts: float = 50.0
    min_power_watts: float = 5.0
    carrier_freq_hz: float = 10000.0

    # Statistics
    total_transmissions: int = 0
    total_bytes_sent: int = 0
    total_errors: int = 0
    detection_events: int = 0

    def transmit(self, data: bytes, channel: AcousticChannel,
                 power_level: float = 1.0) -> Dict:
        """
        Simulate transmitting data through the acoustic channel.

        Args:
            data: Raw bytes to transmit
            channel: Acoustic channel model
            power_level: 0.0-1.0 power scaling

        Returns:
            Transmission result dict with success, delay, detection risk, etc.
        """
        data_bits = len(data) * 8

        # Adjust source level by power
        actual_sl = self.source_level_db + 10 * math.log10(max(power_level, 0.01))

        # Calculate channel metrics
        ber = channel.estimate_ber(actual_sl)
        propagation_delay = channel.propagation_delay
        bitrate = min(CommConfig.ACOUSTIC_BANDWIDTH_BPS, channel.estimate_max_bitrate())

        # Transmission time
        tx_time = data_bits / max(bitrate, 1)

        # Expected bit errors
        expected_errors = int(data_bits * ber)

        # Apply FEC: can correct up to 10% errors with Reed-Solomon
        fec_overhead = 1.3  # 30% overhead for RS coding
        coded_bits = int(data_bits * fec_overhead)
        coded_tx_time = coded_bits / max(bitrate, 1)

        # After FEC, effective BER is much lower
        if ber < 0.05:  # Can correct
            effective_errors = 0
            success = True
        elif ber < 0.15:
            effective_errors = max(0, expected_errors - int(data_bits * 0.1))
            success = effective_errors == 0
        else:
            effective_errors = expected_errors
            success = False

        # Detection risk: how likely enemy passive sonar detects us
        detection_range_km = self._detection_range(actual_sl, channel)
        detection_risk = min(1.0, detection_range_km / 50.0)

        # Update stats
        self.total_transmissions += 1
        self.total_bytes_sent += len(data)
        self.total_errors += effective_errors
        if detection_risk > 0.5:
            self.detection_events += 1

        return {
            "success": success,
            "data_size_bytes": len(data),
            "data_size_bits": data_bits,
            "coded_bits": coded_bits,
            "bitrate_bps": bitrate,
            "tx_time_sec": coded_tx_time,
            "propagation_delay_sec": propagation_delay,
            "total_delay_sec": coded_tx_time + propagation_delay,
            "ber": ber,
            "expected_errors": expected_errors,
            "effective_errors": effective_errors,
            "channel_condition": channel.condition.value,
            "detection_risk": detection_risk,
            "detection_range_km": detection_range_km,
            "source_level_db": actual_sl,
            "snr_db": actual_sl - channel.transmission_loss_db - channel.ambient_noise_db,
            "power_watts": self.min_power_watts + power_level * (
                self.max_power_watts - self.min_power_watts),
        }

    def _detection_range(self, source_level_db: float,
                          channel: AcousticChannel) -> float:
        """Estimate range at which transmission is detectable by enemy."""
        enemy_sensitivity_db = 60  # Typical passive sonar threshold
        excess_db = source_level_db - enemy_sensitivity_db
        # Invert transmission loss to find range
        detection_range = 10 ** (excess_db / 15) / 1000  # km
        return min(detection_range, 200)

    def get_stats(self) -> Dict:
        return {
            "total_transmissions": self.total_transmissions,
            "total_bytes_sent": self.total_bytes_sent,
            "total_errors": self.total_errors,
            "detection_events": self.detection_events,
            "error_rate": (self.total_errors / max(self.total_bytes_sent * 8, 1)),
        }
