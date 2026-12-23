"""Scientific acceptance of dielectric-breakdown empty-gap closed forms."""

import math
import unittest

from ssislib.dielectric_breakdown_reference import (
    dielectric_breakdown_display_facts,
    empty_gap_field_magnitude,
    empty_gap_potential,
    growth_probabilities,
    growth_weight,
    half_odds_site_fraction,
)


class DielectricBreakdownReferenceTests(unittest.TestCase):
    def test_empty_gap_potential_and_field(self):
        self.assertAlmostEqual(empty_gap_potential(0.0, 4.0, 0.0, 2.0), 0.0, places=15)
        self.assertAlmostEqual(empty_gap_potential(4.0, 4.0, 0.0, 2.0), 2.0, places=15)
        self.assertAlmostEqual(empty_gap_potential(1.0, 4.0, 0.0, 2.0), 0.5, places=15)
        self.assertAlmostEqual(empty_gap_field_magnitude(4.0, 0.0, 2.0), 0.5, places=15)
        self.assertAlmostEqual(empty_gap_field_magnitude(4.0, 2.0, 0.0), 0.5, places=15)

    def test_growth_weights_and_probabilities(self):
        self.assertAlmostEqual(growth_weight(4.0, 0.5), 2.0, places=15)
        self.assertAlmostEqual(growth_weight(2.0, 2.0), 4.0, places=15)
        probs = growth_probabilities((1.0, 1.0, 2.0))
        self.assertAlmostEqual(sum(probs), 1.0, places=15)
        self.assertAlmostEqual(probs[2], 0.5, places=15)
        # Large, finite individual weights must not normalize to all zeros.
        extreme = growth_probabilities((1e308, 1e308, 0.0))
        self.assertEqual(extreme, (0.5, 0.5, 0.0))
        self.assertEqual(half_odds_site_fraction((1e308, 1e308, 0.0)), 1/3)
        concentrated = growth_probabilities(tuple(growth_weight(field, 4.0) for field in (1.0, 1.0, 3.0)))
        self.assertGreater(concentrated[2], 0.9)
        self.assertLess(half_odds_site_fraction(concentrated), half_odds_site_fraction((1.0, 1.0, 1.0)))

    def test_display_facts_and_invalid_inputs(self):
        facts = dielectric_breakdown_display_facts()
        self.assertTrue(facts["empty_gap_has_closed_form"])
        self.assertFalse(facts["channel_field_has_closed_form"])
        self.assertFalse(facts["video_prints_fractal_dimension"])
        self.assertFalse(facts["ssis_owns_growth_walk"])
        with self.assertRaises(ValueError):
            empty_gap_potential(5.0, 4.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            empty_gap_field_magnitude(0.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            growth_weight(-1.0, 1.0)
        with self.assertRaises(ValueError):
            growth_probabilities(())
        with self.assertRaises(ValueError):
            growth_probabilities((0.0, 0.0))
        with self.assertRaises(ValueError):
            empty_gap_potential(math.nan, 1.0, 0.0, 1.0)


if __name__ == "__main__":
    unittest.main()
