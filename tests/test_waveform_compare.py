"""Tests for ssislib.waveform_compare."""

import math
import unittest

from ssislib.waveform_compare import compare_waveforms, waveform_anomalies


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

    def test_integrity_trace_localizes_contiguous_excursions(self) -> None:
        # Zero/one evidence from an external exact verification step.
        # No compression-specific algorithm belongs in this module.
        result = waveform_anomalies([0, 1, 1, 0, 0, 1])
        self.assertEqual(result["excursion_indices"], [1, 2, 5])
        self.assertEqual(result["anomaly_spans"], [{"start": 1, "end": 3}, {"start": 5, "end": 6}])
        self.assertTrue(result["anomaly_detected"])
        self.assertFalse(waveform_anomalies([0, 0])["anomaly_detected"])
        self.assertEqual(waveform_anomalies([1])["anomaly_spans"], [{"start": 0, "end": 1}])
        persistent = waveform_anomalies([0, 1, 1, 0, 0, 1], min_samples=2)
        self.assertEqual(persistent["excursion_indices"], [1, 2, 5])
        self.assertEqual(persistent["anomaly_spans"], [{"start": 1, "end": 3}])

    def test_residual_threshold_is_strict_and_signed(self) -> None:
        ref = [1, 1, 1, 1, 1]
        obs = [0.5, 1.25, 1.5, 0, 1]
        report = waveform_anomalies(obs, reference=ref, tolerance=0.25)
        self.assertEqual(report["residual_wave"], [-0.5, 0.25, 0.5, -1.0, 0.0])
        self.assertEqual(report["excursion_indices"], [0, 2, 3])
        self.assertEqual(report["anomaly_spans"], [{"start": 0, "end": 1}, {"start": 2, "end": 4}])
        self.assertFalse(waveform_anomalies(ref, reference=ref)["anomaly_detected"])

    def test_anomaly_inputs_reject_missing_invalid_and_misaligned_samples(self) -> None:
        for observed in ([], [None], [math.nan], [math.inf], [True], "12"):
            with self.subTest(observed=observed), self.assertRaises(ValueError):
                waveform_anomalies(observed)
        for tolerance in (-1, math.inf, math.nan, True):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                waveform_anomalies([1], tolerance=tolerance)
        for min_samples in (0, 1.5, True):
            with self.subTest(min_samples=min_samples), self.assertRaises(ValueError):
                waveform_anomalies([1], min_samples=min_samples)
        with self.assertRaises(ValueError):
            waveform_anomalies([1, 2], reference=[1])
        with self.assertRaises(ValueError):
            waveform_anomalies([1e308], reference=[-1e308])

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
