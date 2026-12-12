import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from condition_monitor import (  # noqa: E402
    CHANNELS, FAULTS, ConditionMonitor, evaluate, extract_features,
    generate_segment, window_features,
)


class TestGeneration(unittest.TestCase):
    def test_channels_and_length(self):
        seg = generate_segment("healthy", n=100, seed=1)
        self.assertEqual(set(seg.data), set(CHANNELS))
        for ch in CHANNELS:
            self.assertEqual(len(seg.data[ch]), 100)

    def test_unknown_label_rejected(self):
        with self.assertRaises(ValueError):
            generate_segment("explosion")

    def test_thermal_drift_ramps_up(self):
        seg = generate_segment("thermal_drift", seed=3)
        temp = seg.data["temperature_c"]
        self.assertGreater(temp[-10:].mean() - temp[:10].mean(), 25.0)

    def test_stuck_sensor_is_constant(self):
        seg = generate_segment("stuck_sensor", seed=3)
        self.assertAlmostEqual(seg.data["temperature_c"].std(), 0.0, places=9)


class TestFeatures(unittest.TestCase):
    def test_slope_recovers_ramp(self):
        x = np.linspace(0, 50, 100)
        self.assertAlmostEqual(window_features(x)["slope_per_sample"],
                               50 / 99, places=6)

    def test_dominant_frequency(self):
        t = np.arange(100) / 10.0
        x = np.sin(2 * np.pi * 3.0 * t)
        self.assertAlmostEqual(window_features(x)["dominant_freq_hz"], 3.0)

    def test_rms_of_constant(self):
        self.assertAlmostEqual(window_features(np.full(50, 4.0))["rms"], 4.0)


class TestMonitor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.monitor = ConditionMonitor().fit(
            [generate_segment("healthy", seed=1000 + i) for i in range(60)])

    def test_healthy_window_passes(self):
        seg = generate_segment("healthy", seed=777)
        self.assertEqual(self.monitor.classify(seg), "healthy")

    def test_each_fault_classified(self):
        for label in FAULTS[1:]:
            seg = generate_segment(label, seed=555)
            self.assertEqual(self.monitor.classify(seg), label, label)

    def test_holdout_accuracy(self):
        result = evaluate(n_per_class=40)
        self.assertGreaterEqual(result["accuracy"], 0.95)
        for label, recall in result["per_class_recall"].items():
            self.assertGreaterEqual(recall, 0.9, label)


if __name__ == "__main__":
    unittest.main()
