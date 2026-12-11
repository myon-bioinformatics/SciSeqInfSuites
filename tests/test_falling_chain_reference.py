"""Tests for ssislib.falling_chain_reference."""

import math
import unittest

from ssislib.falling_chain_reference import falling_chain_scale, falling_chain_series


class FallingChainReferenceTests(unittest.TestCase):
    def test_1kg_chain_peaks_at_3kg_and_settles_to_1kg(self) -> None:
        t_end = math.sqrt(2.0 / 9.80665)
        at_half_time = falling_chain_scale(0.5 * t_end, mass_kg=1.0, length_m=1.0)
        # Quadratic growth in t: (0.5)^2 * 3 = 0.75 kg (static 0.25 + impulse 0.50)
        self.assertTrue(at_half_time["falling"])
        self.assertEqual(at_half_time["static_coeff"], 1.0)
        self.assertEqual(at_half_time["impulse_coeff"], 2.0)
        self.assertEqual(at_half_time["total_coeff"], 3.0)
        self.assertAlmostEqual(float(at_half_time["static_mass_kg"]), 0.25, places=12)
        self.assertAlmostEqual(float(at_half_time["impulse_mass_kg"]), 0.50, places=12)
        self.assertAlmostEqual(float(at_half_time["scale_mass_kg"]), 0.75, places=12)

        at_peak = falling_chain_scale(t_end, mass_kg=1.0, length_m=1.0)
        self.assertAlmostEqual(float(at_peak["scale_mass_kg"]), 3.0, places=12)
        self.assertAlmostEqual(float(at_peak["max_scale_mass_kg"]), 3.0, places=12)

        after = falling_chain_scale(t_end + 0.1, mass_kg=1.0, length_m=1.0)
        self.assertFalse(after["falling"])
        self.assertEqual(after["total_coeff"], 1.0)
        self.assertAlmostEqual(float(after["scale_mass_kg"]), 1.0, places=12)

    def test_intermediate_time_series_monotone_and_bounded(self) -> None:
        series = falling_chain_series(mass_kg=2.0, length_m=1.5, steps=8)
        self.assertEqual(len(series), 9)
        self.assertEqual(series[0]["scale_mass_kg"], 0.0)
        self.assertAlmostEqual(float(series[4]["scale_mass_kg"]), 1.5, places=12)  # 3*2*(0.5)^2
        self.assertAlmostEqual(float(series[-1]["scale_mass_kg"]), 6.0, places=12)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            falling_chain_scale(-0.1)
        with self.assertRaises(ValueError):
            falling_chain_scale(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            falling_chain_scale(0.1, mass_kg=0.0)
        with self.assertRaises(ValueError):
            falling_chain_scale(0.1, length_m=math.nan)
        with self.assertRaises(ValueError):
            falling_chain_series(steps=0)


if __name__ == "__main__":
    unittest.main()
