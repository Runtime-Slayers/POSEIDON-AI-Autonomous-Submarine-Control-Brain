"""
PROJECT POSEIDON - Synthetic Sonar Data Generator
===================================================
Generates realistic synthetic sonar spectrograms for
training the AI sonar classifier.

Each vessel type has distinct acoustic characteristics:
- Submarines: Low-freq machinery tones, blade rate
- Surface warships: Broadband, strong low freq
- Merchants: Heavy low freq, propeller cavitation
- Fishing: Variable, engine noise
- Whales: Biological vocalization patterns
- Noise: Random ambient ocean
- Torpedoes: High freq active seeker
"""

import math
import numpy as np
from typing import Tuple, List, Dict, Optional


# Contact type to class index mapping
CLASS_NAMES = [
    "submarine",
    "surface_warship",
    "merchant",
    "whale",
    "noise",
    "torpedo",
    "fishing",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)


def generate_spectrogram(contact_type: str, freq_bins: int = 64,
                          time_steps: int = 128,
                          snr_db: float = 15.0,
                          seed: int = None) -> np.ndarray:
    """
    Generate a synthetic sonar spectrogram for a given contact type.
    Returns a 2D numpy array of shape (freq_bins, time_steps).
    Values are in dB-like scale (0-1 normalized).
    """
    if seed is not None:
        np.random.seed(seed)

    # Base: ocean ambient noise
    spec = np.random.randn(freq_bins, time_steps) * 0.1

    # Frequency axis: 0 to 2000 Hz mapped to freq_bins
    freq_scale = np.linspace(0, 2000, freq_bins)
    time_scale = np.linspace(0, 10, time_steps)  # 10 seconds

    snr_factor = 10 ** (snr_db / 20.0) * 0.01

    if contact_type == "submarine":
        # Narrowband tonal at ~100-200 Hz (machinery)
        for tone in [120, 180, 250]:
            tone_idx = int(tone / 2000 * freq_bins)
            if 0 <= tone_idx < freq_bins:
                width = max(1, int(freq_bins * 0.015))
                for di in range(-width, width + 1):
                    idx = tone_idx + di
                    if 0 <= idx < freq_bins:
                        intensity = snr_factor * math.exp(-0.5 * (di/max(width,1))**2)
                        spec[idx, :] += intensity * (
                            1 + 0.1 * np.sin(2 * np.pi * 0.3 * time_scale))

        # Blade rate harmonics
        blade_rate = 7.0  # Hz
        for harmonic in range(1, 5):
            f = blade_rate * harmonic
            fidx = int(f / 2000 * freq_bins)
            if 0 <= fidx < freq_bins:
                spec[fidx, :] += snr_factor * 0.3

        # Very little broadband
        spec[:int(freq_bins*0.2), :] += snr_factor * 0.05

    elif contact_type == "surface_warship":
        # Strong broadband low frequency
        for i in range(freq_bins):
            f = freq_scale[i]
            if f < 500:
                spec[i, :] += snr_factor * 0.4 * (1 - f/500)
            elif f < 1000:
                spec[i, :] += snr_factor * 0.1

        # Propulsion tones
        for tone in [60, 120, 180, 360]:
            tidx = int(tone / 2000 * freq_bins)
            if 0 <= tidx < freq_bins:
                spec[tidx, :] += snr_factor * 0.8

        # Flow noise (broadband)
        spec[:, :] += snr_factor * 0.05 * np.random.randn(freq_bins, time_steps)

    elif contact_type == "merchant":
        # Very strong low frequency
        for i in range(freq_bins):
            f = freq_scale[i]
            if f < 200:
                spec[i, :] += snr_factor * 0.6 * (1 - f/200)

        # Propeller cavitation (broadband noise above cavitation onset)
        cav_bin = int(80 / 2000 * freq_bins)
        spec[cav_bin:, :] += snr_factor * 0.15

        # Engine harmonics
        engine_rpm = 90  # RPM -> Hz = RPM/60
        engine_freq = engine_rpm / 60.0
        for h in range(1, 10):
            fidx = int(engine_freq * h / 2000 * freq_bins)
            if 0 <= fidx < freq_bins:
                spec[fidx, :] += snr_factor * 0.5

    elif contact_type == "whale":
        # Biological: sweeping tones, clicks
        # Blue whale calls: 15-30 Hz
        for t in range(time_steps):
            phase = t / time_steps
            # Descending frequency sweep
            f = 50 - 30 * phase
            fidx = int(max(0, f) / 2000 * freq_bins)
            if 0 <= fidx < freq_bins:
                spec[fidx, t] += snr_factor * 0.8

        # Click trains (high frequency bursts)
        click_times = np.random.choice(time_steps, size=8, replace=False)
        for ct in click_times:
            for fi in range(int(freq_bins*0.3), int(freq_bins*0.8)):
                spec[fi, ct] += snr_factor * 0.4

        # Inter-pulse intervals (characteristic pattern)
        for t in range(0, time_steps, time_steps // 6):
            if t < time_steps:
                spec[:int(freq_bins*0.1), t:min(t+3, time_steps)] += (
                    snr_factor * 0.6)

    elif contact_type == "torpedo":
        # High frequency active seeker
        seeker_freq = 1500  # Hz
        fidx = int(seeker_freq / 2000 * freq_bins)
        width = max(1, int(freq_bins * 0.03))
        for di in range(-width, width + 1):
            idx = fidx + di
            if 0 <= idx < freq_bins:
                spec[idx, :] += snr_factor * 1.0

        # Propulsion noise (high speed)
        spec[:, :] += snr_factor * 0.2

        # Engine whine (increasing frequency = closing)
        for t in range(time_steps):
            f = 800 + 200 * (t / time_steps)
            fi = int(f / 2000 * freq_bins)
            if 0 <= fi < freq_bins:
                spec[fi, t] += snr_factor * 0.5

    elif contact_type == "fishing":
        # Small engine
        engine_freq = 200
        for h in range(1, 4):
            fidx = int(engine_freq * h / 2000 * freq_bins)
            if 0 <= fidx < freq_bins:
                spec[fidx, :] += snr_factor * 0.3

        # Intermittent (nets, winches)
        for burst_start in range(0, time_steps, time_steps // 3):
            burst_end = min(burst_start + time_steps // 6, time_steps)
            spec[int(freq_bins*0.1):int(freq_bins*0.4),
                 burst_start:burst_end] += snr_factor * 0.3

    elif contact_type == "noise":
        # Just ambient noise with some random structure
        # Ocean noise floor shape (louder at low freq)
        for i in range(freq_bins):
            f = freq_scale[i]
            noise_shape = 1.0 / (1 + f / 100)
            spec[i, :] += noise_shape * snr_factor * 0.2

        # Random transients
        n_transients = np.random.randint(2, 8)
        for _ in range(n_transients):
            ti = np.random.randint(0, time_steps)
            fi = np.random.randint(0, freq_bins)
            spec[max(0,fi-2):min(freq_bins,fi+3),
                 max(0,ti-1):min(time_steps,ti+2)] += snr_factor * 0.15

    # Add noise
    noise = np.random.randn(freq_bins, time_steps) * 0.05
    spec += noise

    # Normalize to 0-1
    spec = spec - spec.min()
    if spec.max() > 0:
        spec = spec / spec.max()

    return spec.astype(np.float32)


def generate_dataset(samples_per_class: int = 500,
                     freq_bins: int = 64,
                     time_steps: int = 128,
                     snr_range: Tuple[float, float] = (5.0, 30.0)
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a complete training dataset.
    Returns (data, labels) arrays.
    data shape: (N, 1, freq_bins, time_steps) - CNN ready
    labels shape: (N,)
    """
    all_data = []
    all_labels = []

    for class_name in CLASS_NAMES:
        class_idx = CLASS_TO_IDX[class_name]

        for i in range(samples_per_class):
            snr = np.random.uniform(snr_range[0], snr_range[1])
            spec = generate_spectrogram(
                class_name, freq_bins, time_steps, snr, seed=None
            )
            all_data.append(spec)
            all_labels.append(class_idx)

    data = np.array(all_data, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int64)

    # Shuffle
    indices = np.random.permutation(len(data))
    data = data[indices]
    labels = labels[indices]

    # Add channel dimension for CNN: (N, 1, H, W)
    data = data[:, np.newaxis, :, :]

    return data, labels


def generate_train_val_test(samples_per_class: int = 500,
                            val_ratio: float = 0.15,
                            test_ratio: float = 0.15,
                            **kwargs):
    """Generate train/val/test splits."""
    data, labels = generate_dataset(samples_per_class, **kwargs)
    n = len(data)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_test - n_val

    return {
        "train": (data[:n_train], labels[:n_train]),
        "val": (data[n_train:n_train+n_val], labels[n_train:n_train+n_val]),
        "test": (data[n_train+n_val:], labels[n_train+n_val:]),
        "class_names": CLASS_NAMES,
    }
