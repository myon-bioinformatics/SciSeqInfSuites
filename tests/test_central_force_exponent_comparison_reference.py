"""Unit tests for ssislib.central_force_exponent_comparison_reference."""

import math
import unittest

from ssislib.central_force_exponent_comparison_reference import (
    central_force_closed_form_availability,
    central_force_exponent_comparison,
)


class CentralForceExponentComparisonTests(unittest.TestCase):
    def test_workshop_default_contrast(self) -> None:
        out = central_force_exponent_comparison()
        square, cube = out["rows"]
        # n=2: E=-0.875, bound ellipse, periapsis 1/7, apoapsis 1,
        # semi-major axis 4/7, period 2*pi*sqrt((4/7)^3).
        self.assertTrue(square["bound"])
        self.assertEqual(square["outcome"], "bound_ellipse")
        self.assertAlmostEqual(square["specific_energy_j_per_kg"], -0.875, places=12)
        self.assertAlmostEqual(square["r_periapsis_m"], 1.0 / 7.0, places=12)
        self.assertAlmostEqual(square["r_apoapsis_m"], 1.0, places=12)
        self.assertAlmostEqual(square["semi_major_axis_m"], 4.0 / 7.0, places=12)
        self.assertAlmostEqual(
            square["period_s"], 2.0 * math.pi * math.sqrt((4.0 / 7.0) ** 3), places=12
        )
        self.assertEqual(len(square["turning_radii_m"]), 2)
        # n=3: E=-0.375, never bound, no period, single turning radius 1,
        # hyperbolic regime spiralling into the centre.
        self.assertFalse(cube["bound"])
        self.assertEqual(cube["outcome"], "spiral_fall")
        self.assertEqual(cube["regime"], "hyperbolic")
        self.assertAlmostEqual(cube["specific_energy_j_per_kg"], -0.375, places=12)
        self.assertIsNone(cube["period_s"])
        self.assertIsNone(cube["r_apoapsis_m"])
        self.assertEqual(len(cube["turning_radii_m"]), 1)
        self.assertAlmostEqual(cube["turning_radii_m"][0], 1.0, places=12)

    def test_unbound_inverse_square_has_no_period(self) -> None:
        # v_perp=1.5 at r0=1, k=1: E=0.125, e=1.25, periapsis 1.
        square = central_force_exponent_comparison(v_perp0_mps=1.5)["rows"][0]
        self.assertFalse(square["bound"])
        self.assertEqual(square["outcome"], "unbound_escape")
        self.assertAlmostEqual(square["eccentricity"], 1.25, places=12)
        self.assertAlmostEqual(square["r_periapsis_m"], 1.0, places=12)
        self.assertIsNone(square["period_s"])
        self.assertIsNone(square["r_apoapsis_m"])

    def test_inverse_cube_escape_regime(self) -> None:
        # h=1.2 > sqrt(k): trigonometric regime escapes at finite angle.
        cube = central_force_exponent_comparison(v_perp0_mps=1.2)["rows"][1]
        self.assertEqual(cube["regime"], "trigonometric")
        self.assertEqual(cube["outcome"], "escape")
        self.assertIsNotNone(cube["theta_escape_rad"])
        self.assertFalse(cube["bound"])

    def test_closed_form_availability_boundary(self) -> None:
        for n in (2.0, 3.0):
            avail = central_force_closed_form_availability(n)
            self.assertTrue(avail["r_of_theta_elementary"])
            self.assertTrue(avail["turning_radii_elementary"])
            self.assertEqual(avail["route"], "ssis_closed_form")
        avail = central_force_closed_form_availability(2.5)
        self.assertFalse(avail["r_of_theta_elementary"])
        self.assertTrue(avail["effective_potential_exact"])
        self.assertEqual(
            avail["route"],
            "numerical_integration_with_exact_effective_potential",
        )
        self.assertTrue(central_force_closed_form_availability(2.5)["bound_orbit_possible"])
        self.assertFalse(central_force_closed_form_availability(3.0)["bound_orbit_possible"])

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            central_force_exponent_comparison(k=0.0)
        with self.assertRaises(ValueError):
            central_force_exponent_comparison(r0_m=-1.0)
        with self.assertRaises(ValueError):
            central_force_exponent_comparison(v_perp0_mps=0.0)
        with self.assertRaises(ValueError):
            central_force_closed_form_availability(0.0)


if __name__ == "__main__":
    unittest.main()
