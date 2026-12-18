"""Scientific acceptance of Bernoulli + cylinder potential-flow reference."""

import math
import unittest

from ssislib.bernoulli_potential_flow_reference import (
    bernoulli_head,
    cylinder_force_coefficients,
    cylinder_surface_cp,
    cylinder_surface_samples,
    cylinder_surface_speed,
    kutta_joukowski_lift,
    pressure_coefficient,
    pressure_from_bernoulli,
    streamline_head_residual,
)


class BernoulliPotentialFlowReferenceTests(unittest.TestCase):
    def test_bernoulli_round_trip_and_venturi_drop(self):
        rho = 1000.0
        p1 = 101325.0
        h = bernoulli_head(p1, 1.5, 0.0, density_kg_m3=rho)
        p2 = pressure_from_bernoulli(h, 6.0, 0.0, density_kg_m3=rho)
        self.assertAlmostEqual(p1 - p2, 0.5 * rho * (36.0 - 2.25), places=9)
        self.assertAlmostEqual(
            streamline_head_residual(
                [
                    {"pressure_pa": p1, "speed_mps": 1.5, "height_m": 0.0},
                    {"pressure_pa": p2, "speed_mps": 6.0, "height_m": 0.0},
                ],
                density_kg_m3=rho,
            ),
            0.0,
            places=9,
        )

    def test_cylinder_surface_cp_landmarks(self):
        # Stagnation θ=0 → Cp=1; equator θ=π/2 → Cp=1−4=−3 (no circulation).
        self.assertAlmostEqual(cylinder_surface_cp(0.0), 1.0, places=12)
        self.assertAlmostEqual(cylinder_surface_cp(math.pi), 1.0, places=12)
        self.assertAlmostEqual(cylinder_surface_cp(math.pi / 2), -3.0, places=12)
        self.assertAlmostEqual(cylinder_surface_speed(math.pi / 2, freestream_mps=2.0), 4.0, places=12)
        self.assertAlmostEqual(pressure_coefficient(4.0, 2.0), -3.0, places=12)

    def test_dalembert_zero_drag_and_kutta_joukowski_lift(self):
        plain = cylinder_force_coefficients(samples=512)
        self.assertAlmostEqual(plain["drag_coefficient"], 0.0, places=9)
        self.assertAlmostEqual(plain["lift_coefficient"], 0.0, places=9)

        gamma = 2.0
        u = 1.0
        a = 1.0
        circulating = cylinder_force_coefficients(
            freestream_mps=u, radius_m=a, circulation_m2_s=gamma, samples=1024
        )
        self.assertAlmostEqual(circulating["drag_coefficient"], 0.0, places=6)
        self.assertAlmostEqual(
            circulating["lift_coefficient"],
            circulating["kutta_joukowski_cl"],
            places=4,
        )
        self.assertAlmostEqual(circulating["kutta_joukowski_cl"], gamma / (u * a), places=12)
        self.assertAlmostEqual(
            kutta_joukowski_lift(freestream_mps=u, circulation_m2_s=gamma, density_kg_m3=1.0),
            gamma,
            places=12,
        )

    def test_surface_samples_close_and_cover_circle(self):
        rows = cylinder_surface_samples(samples=8, freestream_mps=1.0, radius_m=2.0)
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertAlmostEqual(row["x_m"] ** 2 + row["y_m"] ** 2, 4.0, places=12)
            self.assertAlmostEqual(row["cp"], pressure_coefficient(row["speed_mps"], 1.0), places=12)

    def test_invalid_domains(self):
        with self.assertRaises(ValueError):
            bernoulli_head(0.0, -1.0)
        with self.assertRaises(ValueError):
            pressure_coefficient(1.0, 0.0)
        with self.assertRaises(ValueError):
            cylinder_surface_speed(0.0, radius_m=0.0)
        with self.assertRaises(ValueError):
            cylinder_force_coefficients(samples=4)
        with self.assertRaises(ValueError):
            streamline_head_residual([])


if __name__ == "__main__":
    unittest.main()
