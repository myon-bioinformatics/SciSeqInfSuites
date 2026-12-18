"""Tests for ssislib.gorkov_acoustic_trap_reference."""

import math
import unittest

from ssislib.gorkov_acoustic_trap_reference import (
    gorkov_potential,
    standing_or_twin_field,
    trap_center_acceptance,
)


class GorkovAcousticTrapReferenceTests(unittest.TestCase):
    def test_default_40khz_wavelength(self) -> None:
        field = standing_or_twin_field(0.0)
        self.assertAlmostEqual(field["frequency_hz"], 40_000.0, places=12)
        self.assertAlmostEqual(field["wavelength_m"], 343.0 / 40_000.0, places=12)
        self.assertAlmostEqual(field["pressure_amp_pa"], 0.0, places=12)
        self.assertGreater(field["velocity_amp_mps"], 0.0)

    def test_trap_center_is_potential_minimum(self) -> None:
        pack = trap_center_acceptance(offset_m=5.0e-4)
        self.assertAlmostEqual(float(pack["force_at_center_n"]), 0.0, places=12)
        self.assertGreater(float(pack["hessian_at_center_j_m2"]), 0.0)
        self.assertTrue(pack["is_potential_minimum"])
        self.assertTrue(pack["force_restores_toward_center"])
        self.assertTrue(pack["accepted"])
        self.assertLess(float(pack["force_at_plus_offset_n"]), 0.0)
        self.assertGreater(float(pack["force_at_minus_offset_n"]), 0.0)
        self.assertGreater(
            float(pack["potential_at_plus_offset_j"]),
            float(pack["potential_at_center_j"]),
        )

    def test_force_matches_central_difference_of_potential(self) -> None:
        z = 1.0e-3
        h = 1.0e-6
        force = gorkov_potential(z)["force_z_n"]
        u_plus = gorkov_potential(z + h)["potential_j"]
        u_minus = gorkov_potential(z - h)["potential_j"]
        numerical = -(u_plus - u_minus) / (2.0 * h)
        self.assertAlmostEqual(force, numerical, places=8)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            standing_or_twin_field(0.0, frequency_hz=0.0)
        with self.assertRaises(ValueError):
            standing_or_twin_field(math.nan)
        with self.assertRaises(ValueError):
            gorkov_potential(0.0, radius_m=-1.0)
        with self.assertRaises(ValueError):
            gorkov_potential(0.0, particle_density_kg_m3=0.0)
        with self.assertRaises(ValueError):
            trap_center_acceptance(offset_m=0.0)
        with self.assertRaises(ValueError):
            standing_or_twin_field(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
