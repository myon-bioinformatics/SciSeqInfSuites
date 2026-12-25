"""Scientific acceptance of the observatory chute and lightning path."""

import math
import unittest

from ssislib.observatory_reference import (
    chute_downslope_n,
    chute_normal_n,
    chute_slides,
    conductor_resistance_ohm,
    model_chute_holds,
    model_chute_slides,
    model_conductor_current_a,
    observatory_display_facts,
)
from ssislib.resistivity_reference import resistance_from_resistivity


class ObservatoryReferenceTests(unittest.TestCase):
    def test_model_chute_and_conductor(self):
        self.assertFalse(chute_slides(0.0, 0.5))
        self.assertTrue(model_chute_holds())
        self.assertTrue(model_chute_slides())
        self.assertAlmostEqual(chute_normal_n(2.0, 0.0), 2.0 * 9.80665, places=12)
        self.assertAlmostEqual(chute_downslope_n(2.0, 0.0), 0.0, places=12)
        resistance = resistance_from_resistivity(1.724e-8, 20.0, 1.0e-5)
        self.assertAlmostEqual(conductor_resistance_ohm(), resistance, places=18)
        self.assertAlmostEqual(model_conductor_current_a(), 1.0 / resistance, places=9)
        facts = observatory_display_facts()
        self.assertFalse(facts["video_prints_pitch"])
        self.assertFalse(facts["video_prints_friction"])
        self.assertFalse(facts["video_prints_resistivity"])
        self.assertFalse(facts["video_prints_conductor_length"])
        self.assertFalse(facts["video_prints_conductor_area"])

    def test_slide_matches_the_tangent_comparison(self):
        pitch = math.radians(30.0)
        self.assertEqual(chute_slides(pitch, 0.5), math.tan(pitch) > 0.5)
        self.assertEqual(chute_slides(pitch, 0.7), math.tan(pitch) > 0.7)


if __name__ == "__main__":
    unittest.main()
