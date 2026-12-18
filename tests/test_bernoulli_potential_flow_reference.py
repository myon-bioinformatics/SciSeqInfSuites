"""Scientific acceptance of Bernoulli + cylinder potential-flow reference."""

import math
import unittest

from ssislib.bernoulli_potential_flow_reference import (
    bernoulli_gripper_lift,
    bernoulli_gripper_pressure_drop,
    bernoulli_gripper_radius_samples,
    bernoulli_head,
    cylinder_force_coefficients,
    cylinder_surface_cp,
    cylinder_surface_samples,
    cylinder_surface_speed,
    kutta_joukowski_lift,
    pressure_coefficient,
    pressure_from_bernoulli,
    radial_gap_speed,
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

    def test_bernoulli_gripper_radial_film(self):
        q = 0.02
        r0 = 0.01
        r1 = 0.05
        h = 0.001
        rho = 1.225
        v = radial_gap_speed(q, r0, h)
        self.assertAlmostEqual(v, q / (2.0 * math.pi * r0 * h), places=12)
        drop = bernoulli_gripper_pressure_drop(q, r0, h, density_kg_m3=rho)
        self.assertAlmostEqual(drop, 0.5 * rho * v * v, places=12)
        lift = bernoulli_gripper_lift(
            q,
            outer_radius_m=r1,
            inner_radius_m=r0,
            gap_m=h,
            density_kg_m3=rho,
        )
        expected = (rho * q * q / (4.0 * math.pi * h * h)) * math.log(r1 / r0)
        self.assertAlmostEqual(lift, expected, places=12)
        rows = bernoulli_gripper_radius_samples(
            q,
            outer_radius_m=r1,
            inner_radius_m=r0,
            gap_m=h,
            density_kg_m3=rho,
            samples=5,
        )
        self.assertEqual(len(rows), 5)
        self.assertAlmostEqual(rows[0]["radius_m"], r0, places=12)
        self.assertAlmostEqual(rows[-1]["radius_m"], r1, places=12)
        self.assertGreater(rows[0]["pressure_drop_pa"], rows[-1]["pressure_drop_pa"])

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
        with self.assertRaises(ValueError):
            bernoulli_gripper_lift(
                0.01, outer_radius_m=0.01, inner_radius_m=0.02, gap_m=0.001
            )
        with self.assertRaises(ValueError):
            radial_gap_speed(0.01, 0.0, 0.001)


if __name__ == "__main__":
    unittest.main()
