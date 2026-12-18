"""Tests for ssislib.gorkov_acoustic_trap_reference."""

import math
import unittest

from ssislib.gorkov_acoustic_trap_reference import (
    gorkov_potential,
    standing_wave_amplitudes,
    trap_axis_sample,
    wavelength_m,
)


class GorkovAcousticTrapReferenceTests(unittest.TestCase):
    def test_default_40khz_wavelength(self) -> None:
        lam = wavelength_m()
        self.assertAlmostEqual(lam, 343.0 / 40_000.0, places=12)
        field = standing_wave_amplitudes(0.0)
        self.assertGreater(field["pressure_rms2_pa2"], 0.0)
        self.assertAlmostEqual(field["velocity_rms2_m2_s2"], 0.0, places=12)

    def test_trap_axis_acceptance(self) -> None:
        row = trap_axis_sample()
        self.assertLess(abs(row["trap_force_z_n"]), 1e-9)
        self.assertLess(row["restoring_product"], 0.0)
        self.assertTrue(row["trap_deeper_than_antinode"])
        self.assertAlmostEqual(row["trap_z_m"] / row["wavelength_m"], 0.25, places=12)

    def test_force_matches_central_difference_of_potential(self) -> None:
        z = wavelength_m() * 0.3
        h = 1.0e-7
        force = gorkov_potential(z)["force_z_n"]
        u_plus = gorkov_potential(z + h)["potential_j"]
        u_minus = gorkov_potential(z - h)["potential_j"]
        numerical = -(u_plus - u_minus) / (2.0 * h)
        self.assertAlmostEqual(force, numerical, places=6)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            wavelength_m(freq_hz=0.0)
        with self.assertRaises(ValueError):
            standing_wave_amplitudes(math.nan)
        with self.assertRaises(ValueError):
            gorkov_potential(0.0, radius_m=-1.0)
        with self.assertRaises(ValueError):
            standing_wave_amplitudes(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
