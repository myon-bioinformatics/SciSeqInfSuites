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
        for key in ("acceleration_time_s", "flight_time_s", "total_time_s"):
            self.assertEqual(res[key], 0.0)
        self.assertEqual(res["range_m"], 0.0)

    def test_phase_times_and_release_origin(self) -> None:
        result = analytic_launch(39.3, gravity=9.8)
        for key, expected in (
            ("acceleration_time_s", 0.12112835950016423),
            ("flight_time_s", 0.3962327708397337),
            ("total_time_s", 0.517361130339898),
            ("range_m", 0.9399033800003241),
        ):
            self.assertAlmostEqual(result[key], expected, delta=1e-10)
        self.assertEqual(result["total_time_s"],
                         result["acceleration_time_s"] + result["flight_time_s"])
        elevated = analytic_launch(39.3, gravity=9.8, natural_length_m=0.5)
        self.assertEqual(elevated["acceleration_time_s"], result["acceleration_time_s"])
        self.assertGreater(elevated["flight_time_s"], result["flight_time_s"])

    def test_zero_release_speed_is_not_a_launch(self) -> None:
        angle, gravity, compression = 30.0, 8.0, 0.25
        threshold_k = 2.0 * gravity * math.sin(math.radians(angle)) / compression
        result = analytic_launch(angle, gravity=gravity, compression_m=compression,
                                 spring_k=threshold_k)
        for key in ("v0_mps", "acceleration_time_s", "flight_time_s", "total_time_s", "range_m"):
            self.assertEqual(result[key], 0.0)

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
            find_analytic_optimum(step_deg=50.0)


if __name__ == "__main__":
    unittest.main()
