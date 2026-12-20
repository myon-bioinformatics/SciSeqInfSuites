"""Scientific acceptance of the ideal area-and-lever pressure ratio."""

import unittest

from ssislib.ideal_area_lever_reference import (
    ideal_area_lever_facts,
    ideal_area_lever_pressure_ratio,
)


class IdealAreaLeverReferenceTests(unittest.TestCase):
    def test_equal_arms_leave_the_area_ratio(self):
        row = ideal_area_lever_pressure_ratio(4.0, 2.0)
        self.assertAlmostEqual(row["pressure_ratio"], 2.0, places=15)
        self.assertAlmostEqual(row["arm_ratio"], 1.0, places=15)

    def test_equal_areas_leave_the_arm_ratio(self):
        row = ideal_area_lever_pressure_ratio(3.0, 3.0, arm_in=1.3, arm_out=1.0)
        self.assertAlmostEqual(row["pressure_ratio"], 1.3, places=15)

    def test_moment_identity_holds(self):
        pressure_in = 2.0
        row = ideal_area_lever_pressure_ratio(69.0, 3.4, arm_in=1.3, arm_out=1.0)
        pressure_out = pressure_in * row["pressure_ratio"]
        left = (pressure_out * row["area_out"]) * row["arm_out"]
        right = (pressure_in * row["area_in"]) * row["arm_in"]
        self.assertAlmostEqual(left, right, places=12)

    def test_facts_leave_identity_checks_to_aoi(self):
        facts = ideal_area_lever_facts()
        self.assertTrue(facts["aoi_owns_identity_checks"])
        self.assertIn("A_in / A_out", facts["pressure_ratio"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            ideal_area_lever_pressure_ratio(1.0, 0.0)
        with self.assertRaises(ValueError):
            ideal_area_lever_pressure_ratio(1.0, 1.0, arm_in=-1.0)
