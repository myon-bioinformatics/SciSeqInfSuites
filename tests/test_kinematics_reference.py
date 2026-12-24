"""Scientific acceptance of constant-acceleration kinematics closed forms."""

import math
import unittest

from ssislib.kinematics_reference import (
    constant_acceleration_position,
    constant_acceleration_velocity,
    constant_acceleration_velocity_squared,
    projectile_flight_time,
    projectile_max_height,
    projectile_range,
    rest_drop_time,
)


class KinematicsReferenceTests(unittest.TestCase):
    def test_constant_acceleration_identities(self):
        self.assertAlmostEqual(constant_acceleration_velocity(2.0, 3.0, 4.0), 14.0, places=15)
        self.assertAlmostEqual(constant_acceleration_position(1.0, 2.0, 3.0, 4.0), 33.0, places=15)
        self.assertAlmostEqual(constant_acceleration_velocity_squared(2.0, 3.0, 4.0), 28.0, places=15)

    def test_projectile_range_matches_flight(self):
        speed, angle, gravity = 20.0, math.radians(30.0), 10.0
        flight = projectile_flight_time(speed, angle, gravity)
        horizontal = speed * math.cos(angle)
        self.assertAlmostEqual(projectile_range(speed, angle, gravity), horizontal * flight, places=12)
        self.assertAlmostEqual(
            projectile_max_height(speed, angle, gravity),
            (speed * math.sin(angle)) ** 2 / (2.0 * gravity),
            places=12,
        )
        self.assertGreater(
            projectile_range(speed, math.radians(45.0), gravity),
            projectile_range(speed, math.radians(30.0), gravity),
        )

    def test_rest_drop_time_inverts_the_position_formula(self):
        drop, gravity = 0.08, 9.80665
        time_s = rest_drop_time(drop, gravity)
        self.assertAlmostEqual(time_s, math.sqrt(2.0 * drop / gravity), places=12)
        self.assertAlmostEqual(
            constant_acceleration_position(0.0, 0.0, gravity, time_s),
            drop,
            places=12,
        )
        self.assertEqual(rest_drop_time(0.0, gravity), 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            constant_acceleration_velocity(1.0, 1.0, -0.1)
        with self.assertRaises(ValueError):
            constant_acceleration_velocity_squared(0.0, -1.0, 1.0)
        with self.assertRaises(ValueError):
            projectile_range(10.0, 0.0, 9.8)
        with self.assertRaises(ValueError):
            projectile_range(10.0, math.pi / 2.0, 9.8)


if __name__ == "__main__":
    unittest.main()
