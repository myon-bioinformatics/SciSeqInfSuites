"""Scientific acceptance of centripetal closed forms."""

import unittest

from ssislib.centripetal_reference import (
    centripetal_acceleration,
    centripetal_acceleration_from_omega,
    centripetal_force,
)


class CentripetalReferenceTests(unittest.TestCase):
    def test_acceleration_and_force_hand_identity(self):
        self.assertAlmostEqual(centripetal_acceleration(6.0, 3.0), 12.0, places=15)
        self.assertAlmostEqual(centripetal_force(2.0, 6.0, 3.0), 24.0, places=15)
        self.assertAlmostEqual(centripetal_acceleration_from_omega(4.0, 2.0), 32.0, places=15)

    def test_magnitudes_are_nonnegative_and_independent_of_speed_sign(self):
        self.assertGreaterEqual(centripetal_acceleration(0.0, 1.0), 0.0)
        self.assertGreater(centripetal_force(1.5, -4.0, 2.0), 0.0)
        self.assertAlmostEqual(
            centripetal_acceleration(5.0, 2.5),
            centripetal_acceleration(-5.0, 2.5),
            places=15,
        )
        self.assertAlmostEqual(
            centripetal_acceleration_from_omega(3.0, 1.0),
            centripetal_acceleration_from_omega(-3.0, 1.0),
            places=15,
        )

    def test_speed_and_omega_forms_match_when_v_equals_omega_r(self):
        omega, radius, mass = 2.5, 1.2, 3.0
        speed = omega * radius
        from_speed = centripetal_acceleration(speed, radius)
        from_omega = centripetal_acceleration_from_omega(omega, radius)
        self.assertAlmostEqual(from_speed, from_omega, places=15)
        self.assertAlmostEqual(centripetal_force(mass, speed, radius), mass * from_speed, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            centripetal_acceleration(1.0, 0.0)
        with self.assertRaises(ValueError):
            centripetal_force(0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            centripetal_acceleration_from_omega(1.0, -2.0)
        with self.assertRaises(ValueError):
            centripetal_acceleration(True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            centripetal_force(1.0, float("nan"), 1.0)


if __name__ == "__main__":
    unittest.main()
