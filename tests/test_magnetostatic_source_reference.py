"""Scientific acceptance of magnetostatic source closed forms."""

import math
import unittest

from ssislib.magnetostatic_source_reference import (
    circular_loop_axis_field,
    circular_loop_center_field,
    infinite_straight_wire_field,
    long_solenoid_interior_field,
)
from ssislib.maxwell_vacuum_reference import MU_0


class MagnetostaticSourceReferenceTests(unittest.TestCase):
    def test_infinite_wire_hand_identity(self):
        current = 2.0
        radius = 0.05
        expected = MU_0 * current / (2.0 * math.pi * radius)
        self.assertAlmostEqual(
            infinite_straight_wire_field(current, radius),
            expected,
            places=18,
        )

    def test_wire_and_solenoid_follow_current_sign(self):
        self.assertGreater(infinite_straight_wire_field(1.5, 0.02), 0.0)
        self.assertLess(infinite_straight_wire_field(-1.5, 0.02), 0.0)
        self.assertEqual(infinite_straight_wire_field(0.0, 0.02), 0.0)
        self.assertGreater(long_solenoid_interior_field(1000.0, 0.4), 0.0)
        self.assertLess(long_solenoid_interior_field(1000.0, -0.4), 0.0)

    def test_solenoid_reuses_mu0_and_matches_wire_scale(self):
        turns = 500.0
        current = 1.2
        expected = MU_0 * turns * current
        self.assertAlmostEqual(
            long_solenoid_interior_field(turns, current),
            expected,
            places=18,
        )
        # Interior solenoid field is independent of a radial distance argument.
        self.assertAlmostEqual(
            long_solenoid_interior_field(turns, current, mu0=MU_0),
            expected,
            places=18,
        )

    def test_circular_loop_center_and_axis(self):
        current, radius = 2.0, 0.1
        center = circular_loop_center_field(current, radius)
        self.assertAlmostEqual(center, MU_0 * current / (2.0 * radius), places=18)
        self.assertAlmostEqual(circular_loop_axis_field(current, radius, 0.0), center, places=18)
        axis = circular_loop_axis_field(current, radius, radius)
        expected = MU_0 * current * radius * radius / (2.0 * (2.0 * radius * radius) ** 1.5)
        self.assertAlmostEqual(axis, expected, places=18)
        self.assertLess(abs(axis), abs(center))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            infinite_straight_wire_field(1.0, 0.0)
        with self.assertRaises(ValueError):
            infinite_straight_wire_field(1.0, 0.1, mu0=0.0)
        with self.assertRaises(ValueError):
            infinite_straight_wire_field(True, 0.1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            infinite_straight_wire_field(float("nan"), 0.1)
        with self.assertRaises(ValueError):
            long_solenoid_interior_field(0.0, 1.0)
        with self.assertRaises(ValueError):
            long_solenoid_interior_field(100.0, float("inf"))
        with self.assertRaises(ValueError):
            circular_loop_center_field(1.0, 0.0)
        with self.assertRaises(ValueError):
            circular_loop_axis_field(1.0, 0.1, float("nan"))


if __name__ == "__main__":
    unittest.main()
