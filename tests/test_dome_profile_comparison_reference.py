"""Unit tests for ssislib.dome_profile_comparison_reference (#1118)."""

import math
import unittest

from ssislib.dome_profile_comparison_reference import dome_profile_comparison


class DomeProfileComparisonTests(unittest.TestCase):
    def test_hemisphere_springing_matches_hand_values(self) -> None:
        # a = R = 10 m, q = 8000 N/m2, cone half-angle 45 degrees.
        result = dome_profile_comparison(
            springing_radius_m=10.0,
            springing_angle_rad=math.pi / 2,
            cone_half_angle_rad=math.pi / 4,
            surface_load_newtons_per_square_meter=8000.0,
            sample_count=25,
        )
        springing = result["springing"]
        self.assertAlmostEqual(result["sphere_radius_m"], 10.0, places=12)
        self.assertFalse(result["tangent_matched"])
        # Sphere at the equator: N_phi = -qR, N_theta = +qR, ring tension 0.
        self.assertAlmostEqual(
            springing["spherical_n_phi_n_per_m"], -80_000.0, places=6)
        self.assertAlmostEqual(
            springing["spherical_n_theta_n_per_m"], 80_000.0, places=6)
        self.assertAlmostEqual(
            springing["spherical_ring_tension_n"], 0.0, places=6)
        # Cone: N_s = N_theta = -q*a at alpha = 45 degrees, T = q*a^2/sqrt(2).
        self.assertAlmostEqual(
            springing["conical_n_s_n_per_m"], -80_000.0, places=6)
        self.assertAlmostEqual(
            springing["conical_n_theta_n_per_m"], -80_000.0, places=6)
        self.assertAlmostEqual(
            springing["conical_ring_tension_n"],
            8000.0 * 100.0 / math.sqrt(2.0), places=6)
        self.assertAlmostEqual(
            springing["hoop_difference_n_per_m"], -160_000.0, places=6)
        self.assertTrue(result["spherical_hoop_tensile_at_springing"])
        self.assertFalse(result["conical_hoop_tensile_anywhere"])

    def test_tangent_matched_default_and_sample_grid(self) -> None:
        result = dome_profile_comparison(springing_angle_rad=math.radians(60))
        self.assertTrue(result["tangent_matched"])
        self.assertAlmostEqual(
            result["cone_half_angle_rad"], math.radians(60), places=12)
        self.assertAlmostEqual(
            result["sphere_radius_m"],
            10.0 / math.sin(math.radians(60)), places=9)
        rows = result["samples"]
        self.assertEqual(len(rows), 25)
        self.assertAlmostEqual(rows[-1]["parallel_radius_m"], 10.0, places=12)
        self.assertAlmostEqual(
            rows[-1]["spherical_phi_rad"], math.radians(60), places=12)
        # Self-weight hoop contrast along the whole profile.
        self.assertTrue(all(row["conical_n_theta_n_per_m"] < 0.0 for row in rows))
        self.assertLess(rows[0]["spherical_n_theta_n_per_m"], 0.0)
        self.assertGreater(rows[-1]["spherical_n_theta_n_per_m"], 0.0)

    def test_zero_load_is_zero_everywhere(self) -> None:
        result = dome_profile_comparison(
            surface_load_newtons_per_square_meter=0.0)
        self.assertTrue(all(
            row["spherical_n_theta_n_per_m"] == 0.0
            and row["conical_ring_tension_n"] == 0.0
            for row in result["samples"]))
        self.assertFalse(result["spherical_hoop_tensile_at_springing"])

    def test_invalid_inputs_raise(self) -> None:
        for kwargs in (
            {"springing_radius_m": 0.0},
            {"springing_angle_rad": 0.0},
            {"springing_angle_rad": math.pi},
            {"cone_half_angle_rad": math.pi / 2},
            {"surface_load_newtons_per_square_meter": -1.0},
            {"sample_count": 1},
            {"sample_count": 402},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    dome_profile_comparison(**kwargs)


if __name__ == "__main__":
    unittest.main()
