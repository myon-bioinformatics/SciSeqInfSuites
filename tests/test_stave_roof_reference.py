"""Scientific acceptance of snow sliding on a pitched roof."""

import math
import unittest

from ssislib.stave_roof_reference import (
    model_snow_holds,
    model_snow_slides,
    roof_downslope_n,
    roof_normal_n,
    snow_slides,
    stave_roof_display_facts,
)


class StaveRoofReferenceTests(unittest.TestCase):
    def test_flat_roof_holds_and_steep_model_slides(self):
        self.assertFalse(snow_slides(0.0, 0.5))
        self.assertTrue(model_snow_holds())
        self.assertTrue(model_snow_slides())
        self.assertAlmostEqual(roof_normal_n(2.0, 0.0), 2.0 * 9.80665, places=12)
        self.assertAlmostEqual(roof_downslope_n(2.0, 0.0), 0.0, places=12)
        facts = stave_roof_display_facts()
        self.assertFalse(facts["video_prints_pitch"])
        self.assertFalse(facts["video_prints_friction"])

    def test_slide_matches_the_tangent_comparison(self):
        pitch = math.radians(45.0)
        self.assertEqual(snow_slides(pitch, 0.9), math.tan(pitch) > 0.9)
        self.assertEqual(snow_slides(pitch, 1.1), math.tan(pitch) > 1.1)

    def test_rejects_a_vertical_pitch_and_a_negative_coefficient(self):
        with self.assertRaises(ValueError):
            snow_slides(math.pi / 2.0, 0.5)
        with self.assertRaises(ValueError):
            snow_slides(0.2, -0.1)
        with self.assertRaises(ValueError):
            roof_normal_n(0.0, 0.2)


if __name__ == "__main__":
    unittest.main()
