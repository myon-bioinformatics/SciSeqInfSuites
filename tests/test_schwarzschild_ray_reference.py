"""Scientific acceptance of the Schwarzschild ray thresholds."""
import math
import unittest

from ssislib.einstein_gr_reference import schwarzschild_radius_m, shadow_over_horizon_ratio
from ssislib.schwarzschild_ray_reference import (
    critical_impact_parameter_m,
    photon_sphere_radius_m,
    schwarzschild_ray_facts,
    weak_field_deflection_rad,
)


class SchwarzschildRayReferenceTests(unittest.TestCase):
    def test_photon_sphere_and_critical_impact_use_the_horizon(self):
        mass = 1.0e30
        horizon = schwarzschild_radius_m(mass)
        self.assertAlmostEqual(photon_sphere_radius_m(mass), 1.5 * horizon, places=6)
        self.assertAlmostEqual(
            critical_impact_parameter_m(mass) / (horizon / 2.0),
            3.0 * math.sqrt(3.0),
            places=9,
        )
        self.assertEqual(round(3.0 * math.sqrt(3.0), 1), 5.2)
        self.assertEqual(round(shadow_over_horizon_ratio(), 1), 2.6)

    def test_weak_bend_at_b_10_is_not_the_printed_34_degrees(self):
        # Geometric units: 4 / b radians at b = 10 GM/c^2.
        bend = math.degrees(weak_field_deflection_rad(1.0, 10.0, g_newton=1.0, c_mps=1.0))
        self.assertAlmostEqual(bend, math.degrees(0.4), places=9)
        self.assertLess(bend, 34.0)

    def test_facts_separate_weak_and_printed_bends(self):
        facts = schwarzschild_ray_facts()
        self.assertTrue(facts["weak_field_is_not_the_printed_strong_bend"])
        self.assertEqual(facts["printed_bends_deg"], (34.0, 49.0, 99.0))

    def test_rejects_nonpositive_impact(self):
        with self.assertRaises(ValueError):
            weak_field_deflection_rad(1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
