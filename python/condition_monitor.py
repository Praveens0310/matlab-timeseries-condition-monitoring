"""Sensor time-series condition monitoring (synthetic data, local lab).

Simulates three engine-adjacent sensor channels (exhaust temperature,
intake pressure, vibration), injects labelled fault patterns, extracts
windowed features, and detects/classifies faults against a healthy
baseline. This Python module is the executable mirror of the MATLAB
scripts in ../matlab — same algorithms, same thresholds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FS = 10.0            # sampling rate, Hz
WINDOW = 100         # samples per analysis window (10 s)
CHANNELS = ("temperature_c", "pressure_kpa", "vibration_mm_s")

# Healthy operating point (synthetic, diesel-engine-adjacent magnitudes)
BASELINE = {
    "temperature_c": (420.0, 3.0),    # mean, noise std
    "pressure_kpa": (210.0, 1.5),
    "vibration_mm_s": (2.2, 0.25),
}

FAULTS = ("healthy", "thermal_drift", "pressure_spike",
          "bearing_wear", "stuck_sensor")


@dataclass
class Segment:
    label: str
    data: dict  # channel -> np.ndarray


def generate_segment(label: str, n: int = WINDOW, seed: int = 0) -> Segment:
    """Generate one labelled window of synthetic sensor data."""
    if label not in FAULTS:
        raise ValueError(f"unknown label {label!r}")
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    data = {}
    for ch, (mu, sigma) in BASELINE.items():
        # slow load cycle + sensor noise
        data[ch] = mu + 0.4 * sigma * np.sin(2 * np.pi * 0.05 * t) \
            + rng.normal(0.0, sigma, n)

    if label == "thermal_drift":
        # fouling / cooling degradation: temperature ramps +38 C over window
        data["temperature_c"] = data["temperature_c"] + np.linspace(0, 38, n)
    elif label == "pressure_spike":
        # transient over-pressure events (valve sticking)
        for centre in (25, 60, 85):
            idx = np.arange(n)
            data["pressure_kpa"] = data["pressure_kpa"] \
                + 26.0 * np.exp(-0.5 * ((idx - centre) / 2.0) ** 2)
    elif label == "bearing_wear":
        # rising vibration energy + a 3 Hz tonal component
        ramp = np.linspace(1.0, 3.2, n)
        data["vibration_mm_s"] = data["vibration_mm_s"] * ramp \
            + 1.1 * np.sin(2 * np.pi * 3.0 * t) * ramp
    elif label == "stuck_sensor":
        # temperature channel freezes at a plausible value
        data["temperature_c"] = np.full(n, 421.3)
    return Segment(label=label, data=data)


def window_features(x: np.ndarray) -> dict:
    """Time- and frequency-domain features for one channel window."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    idx = np.arange(n)
    slope = float(np.polyfit(idx, x, 1)[0]) if n > 1 else 0.0
    spectrum = np.abs(np.fft.rfft(x - x.mean()))
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    dom = int(np.argmax(spectrum[1:]) + 1) if n > 2 else 0
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "peak_to_peak": float(x.max() - x.min()),
        "slope_per_sample": slope,
        "dominant_freq_hz": float(freqs[dom]) if n > 2 else 0.0,
    }


def extract_features(segment: Segment) -> dict:
    return {ch: window_features(segment.data[ch]) for ch in CHANNELS}


class ConditionMonitor:
    """Baseline z-score detector with rule-based fault classification.

    Fit on healthy windows only; a window is anomalous when any tracked
    feature deviates by more than `z_threshold` baseline std-devs.
    Classification then uses the fault signatures (which channel, drift
    vs spike vs energy rise vs frozen channel).
    """

    TRACKED = ("mean", "std", "peak_to_peak", "slope_per_sample")

    def __init__(self, z_threshold: float = 6.0):
        self.z_threshold = z_threshold
        self.baseline: dict = {}

    def fit(self, healthy: list[Segment]) -> "ConditionMonitor":
        feats = [extract_features(s) for s in healthy]
        for ch in CHANNELS:
            self.baseline[ch] = {}
            for f in self.TRACKED:
                vals = np.array([ft[ch][f] for ft in feats])
                self.baseline[ch][f] = (float(vals.mean()),
                                        float(vals.std()) or 1e-9)
        return self

    def z_scores(self, segment: Segment) -> dict:
        feats = extract_features(segment)
        return {
            ch: {f: (feats[ch][f] - self.baseline[ch][f][0])
                 / self.baseline[ch][f][1] for f in self.TRACKED}
            for ch in CHANNELS
        }

    def classify(self, segment: Segment) -> str:
        feats = extract_features(segment)
        z = self.z_scores(segment)
        # Frozen channel: near-zero variance is unambiguous.
        for ch in CHANNELS:
            if feats[ch]["std"] < 1e-6:
                return "stuck_sensor"
        anomalous = any(abs(z[ch][f]) > self.z_threshold
                        for ch in CHANNELS for f in self.TRACKED)
        if not anomalous:
            return "healthy"
        # Signature rules, strongest evidence first.
        if z["vibration_mm_s"]["std"] > self.z_threshold:
            return "bearing_wear"
        if z["pressure_kpa"]["peak_to_peak"] > self.z_threshold:
            return "pressure_spike"
        if z["temperature_c"]["slope_per_sample"] > self.z_threshold:
            return "thermal_drift"
        # Fallback: channel with the largest single deviation.
        worst = max(CHANNELS, key=lambda ch: max(abs(z[ch][f])
                                                 for f in self.TRACKED))
        return {"temperature_c": "thermal_drift",
                "pressure_kpa": "pressure_spike",
                "vibration_mm_s": "bearing_wear"}[worst]


def evaluate(n_per_class: int = 40, seed: int = 42) -> dict:
    """Hold-out evaluation: fit on healthy seeds, test on fresh seeds."""
    monitor = ConditionMonitor().fit(
        [generate_segment("healthy", seed=1000 + i) for i in range(60)])
    confusion: dict = {}
    correct = total = 0
    for label in FAULTS:
        for i in range(n_per_class):
            seg = generate_segment(label, seed=seed * 10000 + i)
            pred = monitor.classify(seg)
            confusion[(label, pred)] = confusion.get((label, pred), 0) + 1
            correct += int(pred == label)
            total += 1
    per_class = {
        label: confusion.get((label, label), 0) / n_per_class
        for label in FAULTS
    }
    return {"accuracy": correct / total, "per_class_recall": per_class,
            "confusion": {f"{a}->{b}": c for (a, b), c in confusion.items()}}


if __name__ == "__main__":
    import json
    result = evaluate()
    print(json.dumps(result, indent=2))
