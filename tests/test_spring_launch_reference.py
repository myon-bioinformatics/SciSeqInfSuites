"""Tests for ssislib.spring_launch_reference."""

import math
import unittest

from ssislib.spring_launch_reference import analytic_launch, find_analytic_optimum


class SpringLaunchReferenceTests(unittest.TestCase):
    def test_optimal_angle_is_strictly_below_45_degrees(self) -> None:
        opt = find_analytic_optimum(
            mass_kg=1.0,
            spring_k=200.0,
            compression_m=0.25,
            natural_length_m=0.0,
            gravity=9.8,
        )
        at_45 = analytic_launch(
            45.0,
            mass_kg=1.0,
            spring_k=200.0,
            compression_m=0.25,
            natural_length_m=0.0,
            gravity=9.8,
        )
        self.assertLess(opt["theta_deg"], 45.0)
        self.assertGreater(opt["theta_deg"], 30.0)
        self.assertGreater(opt["range_m"], at_45["range_m"])
        # Central-difference derivative dR/dtheta vanishes at optimum
        eps = 1e-6
        r_plus = analytic_launch(opt["theta_deg"] + eps, mass_kg=1.0, spring_k=200.0, compression_m=0.25, gravity=9.8)["range_m"]
        r_minus = analytic_launch(opt["theta_deg"] - eps, mass_kg=1.0, spring_k=200.0, compression_m=0.25, gravity=9.8)["range_m"]
        self.assertLess(abs(r_plus - r_minus) / (2.0 * eps), 1e-7)

    def test_launch_height_increases_range_and_shifts_optimum(self) -> None:
        opt_flat = find_analytic_optimum(natural_length_m=0.0, gravity=9.8)
        opt_elevated = find_analytic_optimum(natural_length_m=0.5, gravity=9.8)
        self.assertGreater(opt_elevated["range_m"], opt_flat["range_m"])
        self.assertLess(opt_elevated["theta_deg"], opt_flat["theta_deg"])

    def test_insufficient_spring_energy_returns_zero_range(self) -> None:
        res = analytic_launch(
            60.0,
            mass_kg=10.0,
            spring_k=5.0,
            compression_m=0.1,
            gravity=9.8,
        )
        self.assertEqual(res["v0_mps"], 0.0)
        self.assertEqual(res["flight_time_s"], 0.0)
        self.assertEqual(res["range_m"], 0.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            analytic_launch(0.0)
        with self.assertRaises(ValueError):
            analytic_launch(90.0)
        with self.assertRaises(ValueError):
            analytic_launch(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            analytic_launch(45.0, mass_kg=math.nan)
        with self.assertRaises(ValueError):
            analytic_launch(45.0, spring_k=-10.0)
        with self.assertRaises(ValueError):
            analytic_launch(45.0, natural_length_m=-0.1)
        with self.assertRaises(ValueError):
            find_analytic_optimum(tol_deg=2.0)


if __name__ == "__main__":
    unittest.main()
