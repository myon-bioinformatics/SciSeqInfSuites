"""Scientific acceptance of Poisson-ratio strain conventions and a labeled model."""

import math
import unittest

from ssislib.poisson_ratio_reference import (
    PAPER_DATASET_SIZE,
    PAPER_DOI,
    PAPER_OPTIMIZED_NU21,
    PAPER_TRAINING_MINIMUM_NU21,
    VIDEO_WORDING_HORIZONTAL_OVER_VERTICAL,
    VIDEO_YEAR_LABEL,
    engineering_poisson_ratio,
    engineering_strain,
    poisson_from_signed_lengths,
    pressed_auxetic_engineering_example,
    reentrant_honeycomb_poisson_ratio_model,
    video_horizontal_over_vertical,
    video_poisson_display_facts,
)


class PoissonRatioReferenceTests(unittest.TestCase):
    def test_engineering_strain_and_poisson_sign_convention(self):
        self.assertAlmostEqual(engineering_strain(-0.1, 1.0), -0.1, places=15)
        # Conventional tension: axial +, transverse -, engineering nu > 0.
        nu_conv = engineering_poisson_ratio(-0.03, 0.10)
        self.assertAlmostEqual(nu_conv, 0.3, places=15)
        # Auxetic tension: both strains positive, engineering nu < 0.
        nu_aux = engineering_poisson_ratio(0.04, 0.10)
        self.assertAlmostEqual(nu_aux, -0.4, places=15)

    def test_pressed_auxetic_engineering_nu_is_negative(self):
        row = pressed_auxetic_engineering_example()
        self.assertLess(row["axial_strain"], 0.0)
        self.assertLess(row["transverse_strain"], 0.0)
        self.assertTrue(row["got_thinner"])
        self.assertTrue(row["engineering_poisson_ratio_is_negative"])
        self.assertLess(row["engineering_poisson_ratio"], 0.0)
        # Literal signed horizontal/vertical is positive when both changes
        # are negative, so it is not the video's displayed negative value.
        self.assertTrue(row["video_literal_quotient_is_positive"])
        self.assertGreater(row["video_literal_horizontal_over_vertical"], 0.0)
        self.assertAlmostEqual(
            row["engineering_poisson_ratio"],
            -row["transverse_strain"] / row["axial_strain"],
            places=15,
        )

    def test_video_literal_quotient_is_separate_from_engineering_ratio(self):
        literal = video_horizontal_over_vertical(-0.04, -0.10)
        self.assertAlmostEqual(literal, 0.4, places=15)
        engineered = engineering_poisson_ratio(
            engineering_strain(-0.04, 1.0),
            engineering_strain(-0.10, 1.0),
        )
        self.assertAlmostEqual(engineered, -0.4, places=15)
        self.assertNotEqual(literal, engineered)
        lengths = poisson_from_signed_lengths(
            transverse_change=-0.04,
            transverse_original=1.0,
            axial_change=-0.10,
            axial_original=1.0,
        )
        self.assertAlmostEqual(lengths["engineering_poisson_ratio"], -0.4, places=15)
        self.assertAlmostEqual(
            lengths["video_literal_horizontal_over_vertical"], 0.4, places=15
        )

    def test_video_and_matching_paper_values_are_recorded_separately(self):
        facts = video_poisson_display_facts()
        self.assertEqual(VIDEO_YEAR_LABEL, "2023")
        self.assertEqual(facts["video_year_label"], "2023")
        self.assertEqual(
            facts["video_wording"], VIDEO_WORDING_HORIZONTAL_OVER_VERTICAL
        )
        self.assertTrue(facts["video_wording_sign_is_ambiguous"])
        self.assertTrue(facts["video_pressed_auxetic_gets_thinner"])
        self.assertTrue(facts["video_says_calculation_only"])
        self.assertFalse(facts["video_reports_fabricated_measurement"])
        self.assertTrue(facts["caption_says_could_be_3d_printed"])
        self.assertFalse(facts["video_itself_says_3d_printed"])
        self.assertEqual(facts["matching_paper_doi"], PAPER_DOI)
        self.assertEqual(PAPER_DOI, "10.1038/s41467-023-42068-x")
        self.assertEqual(facts["matching_paper_dataset_size"], 965736)
        self.assertEqual(PAPER_DATASET_SIZE, 965736)
        self.assertEqual(facts["matching_paper_optimized_nu21"], -2.711)
        self.assertEqual(PAPER_OPTIMIZED_NU21, -2.711)
        self.assertEqual(facts["matching_paper_training_minimum_nu21"], -1.897)
        self.assertEqual(PAPER_TRAINING_MINIMUM_NU21, -1.897)
        self.assertFalse(facts["paper_values_recomputed"])
        self.assertFalse(facts["optimized_truss_geometry_invented"])

    def test_reentrant_honeycomb_model_is_labeled_and_not_the_paper_lattice(self):
        regular = reentrant_honeycomb_poisson_ratio_model(1.0, math.pi / 6.0)
        self.assertAlmostEqual(regular["nu12"], 1.0, places=12)
        self.assertFalse(regular["auxetic"])
        self.assertFalse(regular["is_paper_lattice"])
        auxetic = reentrant_honeycomb_poisson_ratio_model(2.0, -math.pi / 6.0)
        self.assertAlmostEqual(auxetic["nu12"], -1.0, places=12)
        self.assertTrue(auxetic["auxetic"])
        self.assertEqual(auxetic["model_name"], "gibson_ashby_reentrant_honeycomb_2d")
        self.assertFalse(auxetic["is_paper_lattice"])
        # The model is not claimed to reproduce the paper's -2.711.
        self.assertNotAlmostEqual(auxetic["nu12"], PAPER_OPTIMIZED_NU21, places=3)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            engineering_strain(0.1, 0.0)
        with self.assertRaises(ValueError):
            engineering_poisson_ratio(0.1, 0.0)
        with self.assertRaises(ValueError):
            video_horizontal_over_vertical(0.1, 0.0)
        with self.assertRaises(ValueError):
            pressed_auxetic_engineering_example(axial_change=0.1)
        with self.assertRaises(ValueError):
            reentrant_honeycomb_poisson_ratio_model(1.0, 0.0)
        with self.assertRaises(ValueError):
            engineering_poisson_ratio(math.nan, 0.1)


if __name__ == "__main__":
    unittest.main()
