"""Scientific acceptance of the golden logarithmic-spiral closed form."""

import math
import unittest

from ssislib.golden_spiral_geometry_reference import (
    golden_ratio,
    golden_spiral_geometry_facts,
    golden_spiral_growth_rate,
    golden_spiral_point,
    golden_spiral_radius,
    golden_spiral_state,
)
from ssislib.math_primitives import from_polar


class GoldenSpiralGeometryReferenceTests(unittest.TestCase):
    def test_golden_ratio_and_growth_rate(self):
        phi = golden_ratio()
        self.assertAlmostEqual(phi, 0.5 * (1.0 + math.sqrt(5.0)), places=15)
        self.assertAlmostEqual(phi * phi, phi + 1.0, places=14)
        k = golden_spiral_growth_rate()
        self.assertAlmostEqual(k, 2.0 * math.log(phi) / math.pi, places=15)

    def test_radius_closed_form_and_quarter_turn_multiplier(self):
        a = 1.5
        theta = 0.7
        radius = golden_spiral_radius(theta, a=a)
        self.assertAlmostEqual(
            radius,
            a * math.exp(golden_spiral_growth_rate() * theta),
            places=15,
        )
        later = golden_spiral_radius(theta + 0.5 * math.pi, a=a)
        self.assertAlmostEqual(later / radius, golden_ratio(), places=14)
        self.assertAlmostEqual(golden_spiral_radius(0.0, a=a), a, places=15)

    def test_cartesian_point_reuses_from_polar(self):
        state = golden_spiral_point(math.pi / 3.0, a=2.0)
        x, y = from_polar(state["radius"], state["theta_rad"])
        self.assertAlmostEqual(state["x"], x, places=15)
        self.assertAlmostEqual(state["y"], y, places=15)
        self.assertAlmostEqual(
            math.hypot(state["x"], state["y"]), state["radius"], places=14
        )

    def test_geometry_facts_are_not_a_dissipation_law(self):
        facts = golden_spiral_geometry_facts()
        self.assertTrue(facts["is_geometry"])
        self.assertFalse(facts["is_dissipation_law"])
        self.assertFalse(facts["golden_spin_conserves_energy"])
        self.assertFalse(facts["golden_ratio_self_similarity_is_dissipation"])
        self.assertTrue(facts["aoi_owns_identity_checks"])
        labeled = golden_spiral_state(0.0)
        self.assertTrue(labeled["is_geometry"])
        self.assertFalse(labeled["is_dissipation_law"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            golden_spiral_radius(0.0, a=0.0)
        with self.assertRaises(ValueError):
            golden_spiral_radius(math.nan)
        with self.assertRaises(ValueError):
            golden_spiral_point(0.0, a=-1.0)
        with self.assertRaises(ValueError):
            golden_spiral_radius(1.0e6, a=1.0)


if __name__ == "__main__":
    unittest.main()
