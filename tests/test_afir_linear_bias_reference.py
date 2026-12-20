"""Scientific acceptance of the 1D AFIR-style linear-bias double-well model."""

import math
import unittest

from ssislib.afir_linear_bias_reference import (
    DEFAULT_BARRIER_HEIGHT,
    MODEL_NAME,
    PRODUCT_X,
    REACTANT_X,
    VIDEO_ONE_WATER_ORIENTATIONS_REACTED,
    VIDEO_ONE_WATER_PASS_HEIGHT_EV,
    VIDEO_ORIENTATION_COUNT,
    VIDEO_TWO_WATER_ORIENTATIONS_REACTED,
    VIDEO_TWO_WATER_PASS_HEIGHT_EV,
    apply_then_remove_linear_bias,
    critical_linear_bias,
    double_well_model_energy,
    linear_bias_model_potential,
    linear_bias_model_slope,
    unbiased_model_barrier,
    video_afir_display_facts,
)


class AfirLinearBiasReferenceTests(unittest.TestCase):
    def test_named_model_barrier_and_wells(self):
        self.assertEqual(MODEL_NAME, "afir_linear_bias_double_well")
        self.assertEqual(double_well_model_energy(REACTANT_X), 0.0)
        self.assertEqual(double_well_model_energy(PRODUCT_X), 0.0)
        self.assertEqual(double_well_model_energy(0.0), DEFAULT_BARRIER_HEIGHT)
        self.assertEqual(unbiased_model_barrier(), DEFAULT_BARRIER_HEIGHT)
        # Model barrier is not the video DFT pass height.
        self.assertNotEqual(DEFAULT_BARRIER_HEIGHT, VIDEO_ONE_WATER_PASS_HEIGHT_EV)
        self.assertNotEqual(DEFAULT_BARRIER_HEIGHT, VIDEO_TWO_WATER_PASS_HEIGHT_EV)

    def test_critical_bias_matches_analytic_minimum_slope(self):
        alpha_crit = critical_linear_bias()
        expected = 8.0 * DEFAULT_BARRIER_HEIGHT / (3.0 * math.sqrt(3.0))
        self.assertAlmostEqual(alpha_crit, expected, places=15)
        x_star = 1.0 / math.sqrt(3.0)
        slope_at_star = 4.0 * DEFAULT_BARRIER_HEIGHT * x_star * (
            x_star * x_star - 1.0
        )
        self.assertAlmostEqual(slope_at_star, -alpha_crit, places=12)
        # Numerical slope of F at the critical bias is near a stationary inflection.
        self.assertAlmostEqual(
            linear_bias_model_slope(x_star, alpha_crit),
            0.0,
            places=6,
        )

    def test_sufficient_bias_crosses_then_removing_bias_restores_barrier(self):
        alpha = critical_linear_bias() + 0.1
        row = apply_then_remove_linear_bias(alpha)
        self.assertTrue(row["bias_exceeds_critical"])
        self.assertTrue(row["crossed_to_product"])
        self.assertAlmostEqual(row["walk_terminal_x"], PRODUCT_X, places=15)
        self.assertTrue(row["pushed_path_is_approximate"])
        self.assertFalse(row["path_refined_by_neb"])
        self.assertFalse(row["video_dft_reproduced"])
        self.assertAlmostEqual(
            row["unbiased_barrier_on_approximate_path"],
            DEFAULT_BARRIER_HEIGHT,
            places=12,
        )
        # Bias actually changes the landscape: F(reactant) != E(reactant).
        self.assertNotEqual(
            linear_bias_model_potential(REACTANT_X, alpha),
            double_well_model_energy(REACTANT_X),
        )

    def test_insufficient_bias_does_not_cross(self):
        row = apply_then_remove_linear_bias(0.2)
        self.assertFalse(row["bias_exceeds_critical"])
        self.assertFalse(row["crossed_to_product"])
        self.assertGreater(row["walk_terminal_x"], 0.0)

    def test_video_display_facts_are_labeled_and_not_model_results(self):
        facts = video_afir_display_facts()
        self.assertEqual(facts["source"], "video_display_values")
        self.assertEqual(facts["one_water_orientations_reacted"], 0)
        self.assertEqual(VIDEO_ONE_WATER_ORIENTATIONS_REACTED, 0)
        self.assertEqual(VIDEO_ORIENTATION_COUNT, 96)
        self.assertEqual(facts["one_water_pass_height_ev"], 2.1)
        self.assertEqual(facts["two_water_orientations_reacted"], 67)
        self.assertEqual(VIDEO_TWO_WATER_ORIENTATIONS_REACTED, 67)
        self.assertEqual(facts["two_water_pass_height_ev"], 1.2)
        self.assertFalse(facts["afir_formula_printed"])
        self.assertFalse(facts["gamma_printed"])
        self.assertFalse(facts["every_path_found_guaranteed"])
        self.assertFalse(facts["model_reproduces_video_dft"])
        crossed = apply_then_remove_linear_bias(critical_linear_bias() + 0.1)
        self.assertNotAlmostEqual(
            crossed["model_barrier"], VIDEO_ONE_WATER_PASS_HEIGHT_EV, places=3
        )
        self.assertNotAlmostEqual(
            crossed["model_barrier"], VIDEO_TWO_WATER_PASS_HEIGHT_EV, places=3
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            double_well_model_energy(math.nan)
        with self.assertRaises(ValueError):
            double_well_model_energy(0.0, barrier_height=0.0)
        with self.assertRaises(ValueError):
            linear_bias_model_potential(0.0, math.inf)
        with self.assertRaises(ValueError):
            apply_then_remove_linear_bias(1.0, path_samples=2)
        with self.assertRaises(ValueError):
            apply_then_remove_linear_bias(1.0, path_samples=True)


if __name__ == "__main__":
    unittest.main()
