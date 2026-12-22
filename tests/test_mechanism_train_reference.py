"""Scientific acceptance of the printed mechanism counts."""
import unittest

from ssislib.mechanism_train_reference import mechanism_train_facts, ring_teeth_for_planet


class MechanismTrainReferenceTests(unittest.TestCase):
    def test_ring_teeth_and_cam_arcs(self):
        facts = mechanism_train_facts()
        self.assertEqual(ring_teeth_for_planet(12, 6), 24)
        self.assertEqual(facts["ring_teeth"], 24)
        self.assertEqual(facts["cam_drive_deg"] + facts["cam_dwell_deg"], 360.0)
        self.assertEqual(facts["rack_teeth"], facts["pinion_teeth"])
        self.assertEqual(facts["chain_pistons"], 12)
        self.assertTrue(facts["crossed_belt_reverses"])

    def test_rejects_nonpositive_teeth(self):
        with self.assertRaises(ValueError):
            ring_teeth_for_planet(12, 0)


if __name__ == "__main__":
    unittest.main()
