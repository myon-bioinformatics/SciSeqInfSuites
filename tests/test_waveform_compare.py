"""Tests for ssislib.waveform_compare."""

import math
import unittest

from ssislib.waveform_compare import compare_waveforms


class WaveformCompareTests(unittest.TestCase):
    def test_identical_waveforms_have_zero_distance_and_unit_similarity(self) -> None:
        wave = [0.0, 0.5, 1.2, 0.8, 0.1]
        res = compare_waveforms(wave, wave)
        self.assertEqual(res["l2_distance"], 0.0)
        self.assertEqual(res["rmse"], 0.0)
        self.assertEqual(res["max_abs_diff"], 0.0)
        self.assertEqual(res["relative_energy_change"], 0.0)
        self.assertAlmostEqual(float(res["cosine_similarity"]), 1.0, places=12)
        self.assertEqual(res["peak_shift"], 0)

    def test_voltammogram_peak_shift_and_proximity_perturbation(self) -> None:
        # Taste / voltammogram shift
        ref_taste = [0.1, 0.4, 1.5, 0.6, 0.2]
        obs_taste = [0.1, 0.3, 0.8, 1.4, 0.2]
        taste_diff = compare_waveforms(ref_taste, obs_taste)
        self.assertEqual(taste_diff["peak_shift"], 1)
        self.assertGreater(float(taste_diff["l2_distance"]), 0.0)
        self.assertLess(float(taste_diff["cosine_similarity"]), 1.0)

        # Proximity / baseline perturbation
        baseline = [math.sin(0.2 * i) for i in range(32)]
        perturbed = [b + (0.25 if 12 <= i <= 15 else 0.0) for i, b in enumerate(baseline)]
        prox = compare_waveforms(baseline, perturbed)
        self.assertAlmostEqual(float(prox["max_abs_diff"]), 0.25, places=12)
        self.assertGreater(float(prox["relative_energy_change"]), 0.0)

    def test_zero_reference_energy_returns_none_relative_change(self) -> None:
        res = compare_waveforms([0.0, 0.0, 0.0], [0.0, 0.1, 0.0])
        self.assertIsNone(res["relative_energy_change"])
        self.assertEqual(res["cosine_similarity"], 0.0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_waveforms([], [])
        with self.assertRaises(ValueError):
            compare_waveforms([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            compare_waveforms([1.0, math.nan], [1.0, 2.0])
        with self.assertRaises(ValueError):
            compare_waveforms([True, 1.0], [1.0, 1.0])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            compare_waveforms("12", [1.0, 2.0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
