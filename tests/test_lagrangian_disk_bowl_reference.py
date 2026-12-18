"""Tests for ssislib.lagrangian_disk_bowl_reference."""

import math
import unittest

from ssislib.lagrangian_disk_bowl_reference import (
    euler_lagrange_residuals,
    lagrangian_energies,
    modal_energy_conservation,
    modal_trajectory_sample,
    small_oscillation_modal,
)


class LagrangianDiskBowlReferenceTests(unittest.TestCase):
    def test_modal_frequencies_positive(self) -> None:
        modes = small_oscillation_modal()
        self.assertGreater(modes["omega_x_rad_s"], 0.0)
        self.assertGreater(modes["omega_phi_rad_s"], 0.0)
        self.assertAlmostEqual(
            modes["omega_x_rad_s"],
            math.sqrt(40.0 / 1.25),
            places=12,
        )
        self.assertAlmostEqual(
            modes["omega_phi_rad_s"],
            math.sqrt(9.80665 / 0.2),
            places=12,
        )

    def test_x_mode_is_exact_nonlinear_solution(self) -> None:
        modes = small_oscillation_modal()
        period = modes["period_x_s"]
        for frac in (0.0, 0.1, 0.33, 0.7):
            row = modal_trajectory_sample(frac * period, mode="x", amplitude=0.01)
            self.assertAlmostEqual(row["el_residual_norm"], 0.0, places=12)
            self.assertAlmostEqual(row["phi_rad"], 0.0, places=15)

    def test_phi_mode_linear_el_residual_near_zero(self) -> None:
        modes = small_oscillation_modal()
        period = modes["period_phi_s"]
        for frac in (0.0, 0.125, 0.37, 0.75):
            row = modal_trajectory_sample(frac * period, mode="phi", amplitude=1.0e-3)
            self.assertAlmostEqual(row["el_phi_linear_residual_n_m"], 0.0, places=12)
            self.assertAlmostEqual(row["x_m"], 0.0, places=15)

    def test_energy_conserved_along_modal_samples(self) -> None:
        for mode in ("x", "phi"):
            pack = modal_energy_conservation(mode=mode, samples=16, amplitude=1.0e-3)
            self.assertAlmostEqual(float(pack["energy_drift_j"]), 0.0, places=12)
            self.assertAlmostEqual(float(pack["max_el_residual_norm"]), 0.0, places=10)

    def test_rest_equilibrium_has_zero_el_residual(self) -> None:
        res = euler_lagrange_residuals(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(res["el_residual_norm"], 0.0, places=15)
        e = lagrangian_energies(0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(e["energy_j"], 0.0, places=15)
        self.assertAlmostEqual(e["lagrangian_j"], 0.0, places=15)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            small_oscillation_modal(bowl_mass_kg=0.0)
        with self.assertRaises(ValueError):
            lagrangian_energies(0.0, 0.0, 0.0, math.nan)
        with self.assertRaises(ValueError):
            modal_trajectory_sample(0.0, mode="mid")
        with self.assertRaises(ValueError):
            modal_energy_conservation(samples=1)
        with self.assertRaises(ValueError):
            euler_lagrange_residuals(True, 0.0, 0.0, 0.0, 0.0, 0.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
