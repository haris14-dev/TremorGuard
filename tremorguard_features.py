"""Shared, deterministic TremorGuard window feature extraction.

Both training and live inference import this module so an ESP32/MPU6050
window is transformed in exactly the same way as a dataset window.
"""

from __future__ import annotations

import numpy as np

SAMPLING_RATE_HZ = 50
WINDOW_SIZE = 128
AXES = ("AccX", "AccY", "AccZ")


def _safe_skew(values: np.ndarray) -> float:
    """Return a stable skew estimate without requiring scipy at inference."""
    centred = values - np.mean(values)
    spread = np.std(centred)
    if spread < 1e-12:
        return 0.0
    return float(np.mean((centred / spread) ** 3))


def _signal_features(signal: np.ndarray, sampling_rate_hz: int) -> list[float]:
    """Time and frequency features for one acceleration signal."""
    signal = np.asarray(signal, dtype=np.float64)
    centred = signal - np.mean(signal)
    derivative = np.diff(signal)
    rms = float(np.sqrt(np.mean(signal ** 2)))
    q25, q75 = np.percentile(signal, [25, 75])
    zero_crossings = float(np.count_nonzero(np.diff(np.signbit(centred))))

    spectrum = np.fft.rfft(centred)
    frequencies = np.fft.rfftfreq(signal.size, d=1.0 / sampling_rate_hz)
    power = (np.abs(spectrum) ** 2) / signal.size
    non_dc = frequencies > 0
    valid_freqs = frequencies[non_dc]
    valid_power = power[non_dc]
    total_power = float(np.sum(valid_power)) + 1e-12

    # The accelerometer's canonical Parkinsonian tremor band is 4--7 Hz.
    tremor_band = (valid_freqs >= 4.0) & (valid_freqs <= 7.0)
    broad_tremor_band = (valid_freqs >= 3.0) & (valid_freqs <= 8.0)
    motion_band = (valid_freqs >= 0.5) & (valid_freqs <= 12.0)
    tremor_power = float(np.sum(valid_power[tremor_band]))
    broad_tremor_power = float(np.sum(valid_power[broad_tremor_band]))
    motion_power = float(np.sum(valid_power[motion_band]))

    if np.any(motion_band):
        band_freqs = valid_freqs[motion_band]
        band_power = valid_power[motion_band]
        dominant_frequency = float(band_freqs[np.argmax(band_power)])
        spectral_centroid = float(np.sum(band_freqs * band_power) / (np.sum(band_power) + 1e-12))
    else:
        dominant_frequency = 0.0
        spectral_centroid = 0.0

    normalised_power = valid_power / total_power
    spectral_entropy = float(-np.sum(normalised_power * np.log2(normalised_power + 1e-12)))

    return [
        float(np.mean(signal)),
        float(np.std(signal)),
        float(np.min(signal)),
        float(np.max(signal)),
        float(np.ptp(signal)),
        rms,
        float(np.mean(np.abs(signal))),
        float(np.median(signal)),
        float(q75 - q25),
        _safe_skew(signal),
        float(np.std(derivative)) if derivative.size else 0.0,
        zero_crossings,
        dominant_frequency,
        spectral_centroid,
        tremor_power,
        tremor_power / total_power,
        broad_tremor_power / total_power,
        motion_power / total_power,
        spectral_entropy,
    ]


def feature_names() -> list[str]:
    names: list[str] = []
    suffixes = [
        "mean", "std", "min", "max", "range", "rms", "mean_abs", "median",
        "iqr", "skew", "derivative_std", "zero_crossings", "dominant_frequency_hz",
        "spectral_centroid_hz", "power_4_7hz", "power_4_7hz_ratio",
        "power_3_8hz_ratio", "power_0_5_12hz_ratio", "spectral_entropy",
    ]
    for axis in AXES + ("magnitude",):
        names.extend(f"{axis}_{suffix}" for suffix in suffixes)
    return names


def _matrix_signal_features(signals: np.ndarray, sampling_rate_hz: int) -> np.ndarray:
    """Vectorised equivalent of ``_signal_features`` for ``(windows, samples)``."""
    signals = np.asarray(signals, dtype=np.float64)
    centred = signals - np.mean(signals, axis=1, keepdims=True)
    spread = np.std(centred, axis=1)
    derivative = np.diff(signals, axis=1)
    q25, q75 = np.percentile(signals, [25, 75], axis=1)
    skew = np.divide(
        np.mean(np.divide(centred, spread[:, None], out=np.zeros_like(centred), where=spread[:, None] >= 1e-12) ** 3, axis=1),
        1.0,
    )
    zero_crossings = np.count_nonzero(np.diff(np.signbit(centred), axis=1), axis=1)

    frequencies = np.fft.rfftfreq(signals.shape[1], d=1.0 / sampling_rate_hz)
    power = np.abs(np.fft.rfft(centred, axis=1)) ** 2 / signals.shape[1]
    valid_freqs, valid_power = frequencies[1:], power[:, 1:]
    total_power = np.sum(valid_power, axis=1) + 1e-12
    tremor_band = (valid_freqs >= 4.0) & (valid_freqs <= 7.0)
    broad_tremor_band = (valid_freqs >= 3.0) & (valid_freqs <= 8.0)
    motion_band = (valid_freqs >= 0.5) & (valid_freqs <= 12.0)
    tremor_power = np.sum(valid_power[:, tremor_band], axis=1)
    broad_tremor_power = np.sum(valid_power[:, broad_tremor_band], axis=1)
    motion_power = np.sum(valid_power[:, motion_band], axis=1)
    motion_freqs, motion_values = valid_freqs[motion_band], valid_power[:, motion_band]
    dominant_frequency = motion_freqs[np.argmax(motion_values, axis=1)]
    spectral_centroid = np.sum(motion_values * motion_freqs, axis=1) / (motion_power + 1e-12)
    normalised_power = valid_power / total_power[:, None]
    spectral_entropy = -np.sum(normalised_power * np.log2(normalised_power + 1e-12), axis=1)

    return np.column_stack((
        np.mean(signals, axis=1), spread, np.min(signals, axis=1), np.max(signals, axis=1), np.ptp(signals, axis=1),
        np.sqrt(np.mean(signals ** 2, axis=1)), np.mean(np.abs(signals), axis=1), np.median(signals, axis=1), q75 - q25,
        skew, np.std(derivative, axis=1), zero_crossings, dominant_frequency, spectral_centroid,
        tremor_power, tremor_power / total_power, broad_tremor_power / total_power, motion_power / total_power, spectral_entropy,
    ))


def extract_feature_matrix(windows: np.ndarray, sampling_rate_hz: int = SAMPLING_RATE_HZ) -> np.ndarray:
    """Convert ``(n, 128, 3)`` AccX/AccY/AccZ windows into model features."""
    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim != 3 or windows.shape[1:] != (WINDOW_SIZE, len(AXES)):
        raise ValueError(f"Expected windows shaped (n, {WINDOW_SIZE}, {len(AXES)}); got {windows.shape}.")
    if not np.isfinite(windows).all():
        raise ValueError("Accelerometer windows contain NaN or infinity.")
    signals = [windows[:, :, axis] for axis in range(len(AXES))]
    signals.append(np.linalg.norm(windows, axis=2))
    return np.hstack([_matrix_signal_features(signal, sampling_rate_hz) for signal in signals])


def extract_features(window: np.ndarray, sampling_rate_hz: int = SAMPLING_RATE_HZ) -> np.ndarray:
    """Convert one ``(128, 3)`` window using exactly the training transform."""
    window = np.asarray(window, dtype=np.float64)
    if window.shape != (WINDOW_SIZE, len(AXES)):
        raise ValueError(f"Expected one ({WINDOW_SIZE}, {len(AXES)}) AccX/AccY/AccZ window; got {window.shape}.")
    return extract_feature_matrix(window[np.newaxis, :, :], sampling_rate_hz)[0]
