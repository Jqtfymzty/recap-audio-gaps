"""Offline tests for the public intervention, model, and scoring code."""
import csv
from pathlib import Path
import unittest

import numpy as np
import torch

from fusion import FusionHead, objective
from gaps import choose_start, with_gap
from metrics import METRICS, paired_difference


class Interventions(unittest.TestCase):
    def test_exact_window_and_copy(self):
        x = np.ones((7, 3))
        start = choose_start([0, 1, 1, 1, 1, 1, 1], "toy")
        self.assertEqual(start, 2)
        mask = with_gap(x, start)
        np.testing.assert_array_equal(mask[:, 0], [1, 1, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(x, np.ones_like(x))

    def test_missing_or_short_windows(self):
        self.assertIsNone(choose_start([1] * 5, "toy"))
        self.assertIsNone(choose_start([1, 1, 0, 1, 1, 1, 1], "toy"))
        with self.assertRaises(ValueError):
            with_gap(np.ones((6, 2)), 2)

    def test_repeatable_schedule(self):
        availability = np.ones(50, bool)
        first = [choose_start(availability, "demo", e) for e in range(1, 21)]
        self.assertIn(None, first)
        self.assertTrue(any(start is not None for start in first))
        self.assertEqual(first, [choose_start(availability, "demo", e) for e in range(1, 21)])


class Fusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.tokens = torch.randn(2, 6, 768)
        self.mask = torch.tensor([[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        self.audio = torch.randn(2, 8, 128)
        self.vision = torch.randn(2, 8, 128)

    def test_padding_and_empty_sentence(self):
        for mode in ("query", "mean"):
            head = FusionHead(mode).eval()
            inputs = self.mask, self.audio, self.vision
            baseline = head(self.tokens, *inputs)
            self.assertTrue(torch.isfinite(baseline[0]).all())
            changed = self.tokens.clone()
            changed[:, 3:] += 100
            torch.testing.assert_close(baseline, head(changed, *inputs))

    def test_gradient_paths(self):
        head = FusionHead().eval()
        self.audio.requires_grad_()
        self.vision.requires_grad_()
        pred = head(self.tokens, self.mask, self.audio, self.vision)
        objective(pred, torch.tensor([1.0, -1.0])).backward()
        for feature in (self.audio, self.vision, head.query, head.adapter[0].weight):
            self.assertGreater(feature.grad.abs().sum().item(), 0)


class Evaluation(unittest.TestCase):
    def test_seed_is_not_an_ensemble(self):
        # Two individually wrong MAEs cannot cancel by averaging predictions.
        y = [1, 1, 1]
        ref = [[1, 1, 1], [1, 1, 1]]
        alt = [[0, 0, 1], [2, 2, 1]]
        point, _, _ = paired_difference(y, ref, alt, ["a", "a", "b"], draws=50)
        np.testing.assert_allclose(point, [2 / 3, -100 / 3, 0, -200 / 3])

    def test_paired_sampling_and_neutral_only_draws(self):
        ref = [[-1, 0.5, 0]]
        y = [0, 0, 1]
        for values in paired_difference(y, ref, ref, [1, 2, 3], draws=200):
            np.testing.assert_array_equal(values, np.zeros(4))
        with self.assertRaises(ValueError):
            paired_difference([0, 0, 0], ref, ref, [1, 2, 3])

    def test_historical_table(self):
        with Path(__file__).with_name("results.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        expected = {
            "original": [0.5250, 84.02, 82.53, 53.94],
            "single": [0.5260, 83.86, 83.54, 54.78],
            "mean": [0.5370, 82.76, 82.47, 53.21],
            "text": [0.5212, 83.90, 83.51, 54.50],
            "joint": [0.5047, 85.08, 83.66, 55.10],
        }
        self.assertEqual(len(rows), 30)
        for model, scores in expected.items():
            for condition in ("gap", "intact"):
                subset = [r for r in rows if r["model"] == model and r["condition"] == condition]
                self.assertEqual({int(r["seed"]) for r in subset}, {20261231, 20261232, 20261233})
                if condition == "gap":
                    means = np.mean([[float(r[k]) for k in METRICS] for r in subset], axis=0)
                    self.assertEqual([round(x, n) for x, n in zip(means, [4, 2, 2, 2])], scores)


if __name__ == "__main__":
    unittest.main()
