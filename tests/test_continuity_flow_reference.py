"""Scientific acceptance of incompressible continuity closed forms."""

import unittest

from ssislib.continuity_flow_reference import continuity_missing_speed, volume_flow_rate


class ContinuityFlowReferenceTests(unittest.TestCase):
    def test_missing_speed_hand_identity(self):
        speed = continuity_missing_speed(0.04, 2.0, 0.01)
        self.assertAlmostEqual(speed, 8.0, places=15)
        self.assertAlmostEqual(volume_flow_rate(0.04, 2.0), 0.08, places=15)

    def test_narrower_station_speeds_up_and_reverse_flow_keeps_sign(self):
        faster = continuity_missing_speed(0.02, 1.5, 0.01)
        self.assertGreater(faster, 1.5)
        reverse = continuity_missing_speed(0.02, -1.5, 0.01)
        self.assertLess(reverse, 0.0)
        self.assertAlmostEqual(reverse, -faster, places=15)

    def test_volume_flow_is_conserved(self):
        area1, speed1, area2 = 0.05, 3.0, 0.02
        speed2 = continuity_missing_speed(area1, speed1, area2)
        self.assertAlmostEqual(
            volume_flow_rate(area1, speed1),
            volume_flow_rate(area2, speed2),
            places=15,
        )
        recovered = continuity_missing_speed(area2, speed2, area1)
        self.assertAlmostEqual(recovered, speed1, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            continuity_missing_speed(0.0, 1.0, 0.01)
        with self.assertRaises(ValueError):
            continuity_missing_speed(0.02, 1.0, -0.01)
        with self.assertRaises(ValueError):
            volume_flow_rate(0.02, float("nan"))
        with self.assertRaises(ValueError):
            continuity_missing_speed(True, 1.0, 0.01)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            volume_flow_rate(0.02, float("inf"))


if __name__ == "__main__":
    unittest.main()
