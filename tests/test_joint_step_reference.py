"""Scientific acceptance of the second-order joint step closed form."""
import unittest

from ssislib.joint_step_reference import (
    joint_step_angle,
    joint_step_facts,
    joint_step_metrics,
    underdamped_peak_deg,
)


class JointStepReferenceTests(unittest.TestCase):
    def test_rest_start_and_late_target(self):
        self.assertAlmostEqual(joint_step_angle(0.0, 0.3), 0.0, places=12)
        self.assertAlmostEqual(joint_step_angle(0.0, 1.0), 0.0, places=12)
        self.assertLess(abs(joint_step_angle(4.0, 0.3) - 90.0), 0.01)
        self.assertLess(abs(joint_step_angle(4.0, 1.0) - 90.0), 0.01)

    def test_underdamped_peak_matches_the_printed_123_5(self):
        peak = underdamped_peak_deg()
        self.assertAlmostEqual(peak, 123.50934944339278, places=9)
        self.assertEqual(round(peak, 1), 123.5)
        metrics = joint_step_metrics(0.3)
        self.assertEqual(metrics["regime"], "underdamped")
        self.assertTrue(metrics["overshoot"])

    def test_printed_times_are_the_rounded_band_times(self):
        under = joint_step_metrics(0.3)
        critical = joint_step_metrics(1.0)
        self.assertEqual(round(under["first_band_entry_s"], 2), 0.19)
        self.assertEqual(round(under["settling_time_s"], 2), 1.12)
        self.assertEqual(round(critical["settling_time_s"], 2), 0.57)
        self.assertEqual(critical["regime"], "critically_damped")
        self.assertFalse(critical["overshoot"])
        self.assertLessEqual(joint_step_angle(0.4, 1.0), 90.0)
        self.assertGreater(under["settling_time_s"], critical["settling_time_s"])
        self.assertLess(under["first_band_entry_s"], critical["settling_time_s"])

    def test_facts_leave_identity_checks_to_aoi(self):
        facts = joint_step_facts()
        self.assertTrue(facts["aoi_owns_identity_checks"])
        self.assertTrue(facts["underdamped_settles_later"])
        self.assertEqual(facts["printed_underdamped_peak_deg"], 123.5)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            joint_step_angle(-0.1, 0.3)
        with self.assertRaises(ValueError):
            joint_step_angle(0.1, -0.1)
        with self.assertRaises(ValueError):
            underdamped_peak_deg(damping_ratio=1.0)
        with self.assertRaises(ValueError):
            joint_step_angle(0.1, 0.3, natural_frequency_rad_s=0.0)


if __name__ == "__main__":
    unittest.main()
