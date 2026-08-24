import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ENGINE_DIR = Path(__file__).resolve().parents[1] / "tools" / "scoring_engine"
sys.path.insert(0, str(ENGINE_DIR))

from realtime_joint_action_scorer import (  # noqa: E402
    assess_cycle_quality,
    compute_smoothness_metric,
    compute_trunk_stability_metric,
)


class ScoringMetricTests(unittest.TestCase):
    def test_smoothness_is_stable_across_input_rates(self):
        scores = []
        for fps in (10, 14, 20):
            times = np.arange(0.0, 2.0 + 0.5 / fps, 1.0 / fps)
            signal = 60.0 + 35.0 * (1.0 - np.cos(2.0 * np.pi * times / 2.0))
            scores.append(compute_smoothness_metric(signal, times * 1e9))
        self.assertLess(max(scores) - min(scores), 0.12)

    def test_trunk_metric_uses_neutral_baseline_and_robust_p90(self):
        base = np.zeros(51)
        movement = base.copy()
        movement[10:] = 5.0
        frame = pd.DataFrame({
            "trunk_sagittal_lean": movement,
            "trunk_frontal_lean": base,
        })
        score = compute_trunk_stability_metric(frame, np.arange(51) * 1e8)
        self.assertGreater(score, 4.5)

    def test_too_many_reused_frames_are_quality_rejected(self):
        seq = np.zeros((20, 22, 3), dtype=float)
        seq[15:] = np.arange(5)[:, None, None]
        signal = np.linspace(0.0, 30.0, 20)
        valid, reasons, _ = assess_cycle_quality(
            seq, signal, np.arange(20) * 1e8)
        self.assertFalse(valid)
        self.assertIn("too_many_reused_frames", reasons)

    def test_original_invalid_joint_ratio_is_quality_rejected(self):
        seq = np.random.default_rng(7).normal(size=(20, 22, 3))
        signal = np.linspace(0.0, 30.0, 20)
        valid, reasons, diagnostics = assess_cycle_quality(
            seq, signal, np.arange(20) * 1e8, np.full(20, 10))
        self.assertFalse(valid)
        self.assertIn("invalid_joint_ratio", reasons)
        self.assertLess(diagnostics["median_valid_joint_ratio"], 0.70)


if __name__ == "__main__":
    unittest.main()
