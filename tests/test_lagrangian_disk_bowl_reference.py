"""Tests for ssislib.lagrangian_disk_bowl_reference."""

import math
import unittest

from ssislib.lagrangian_disk_bowl_reference import (
    kinetic_potential,
    manufactured_modal_state,
    small_oscillation_freqs,
)


class LagrangianDiskBowlReferenceTests(unittest.TestCase):
    def test_modal_frequencies_positive(self) -> None:
        freqs = small_oscillation_freqs()
        self.assertLess(freqs["x_eq_m"], 0.0)
        self.assertGreater(freqs["omega_x_rad_s"], 0.0)
        self.assertGreater(freqs["omega_phi_rad_s"], 0.0)
        self.assertAlmostEqual(freqs["omega_x_rad_s"], math.sqrt(80.0 / 1.2), places=12)
        self.assertAlmostEqual(freqs["omega_phi_rad_s"], math.sqrt(9.8 / 0.15), places=12)

    def test_manufactured_modal_el_residuals(self) -> None:
        for t in (0.0, 0.1, 0.37, 1.0):
            row = manufactured_modal_state(t)
            self.assertLess(abs(row["el_x_residual"]), 1e-9)
            self.assertLess(abs(row["el_phi_residual"]), 1e-9)

    def test_energy_samples_finite(self) -> None:
        # Full nonlinear E varies slightly on the product of independent linear
        # modes (cross terms / 1−cosφ); FFSS accepts via EL residuals + RK4 drift.
        for t in (0.0, 0.05, 0.2, 0.5):
            e = manufactured_modal_state(t)["energy_j"]
            self.assertTrue(math.isfinite(e))
        pure_x = [
            manufactured_modal_state(t, amp_phi_rad=0.0)["energy_j"]
            for t in (0.0, 0.1, 0.25, 0.4)
        ]
        self.assertAlmostEqual(max(pure_x), min(pure_x), places=10)

    def test_kinetic_potential_at_rest_equilibrium(self) -> None:
        freqs = small_oscillation_freqs()
        row = kinetic_potential(freqs["x_eq_m"], 0.0, 0.0, 0.0)
        self.assertAlmostEqual(row["kinetic_j"], 0.0, places=15)
        self.assertEqual(row["energy_j"], row["potential_j"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            small_oscillation_freqs(bowl_mass_kg=0.0)
        with self.assertRaises(ValueError):
            kinetic_potential(0.0, 0.0, 0.0, math.nan)
        with self.assertRaises(ValueError):
            manufactured_modal_state(-0.1)
        with self.assertRaises(ValueError):
            manufactured_modal_state(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
