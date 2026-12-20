"""Scientific acceptance of the small-angle pendulum period."""

import math
import unittest

from ssislib.nonlinear_pendulum_reference import nonlinear_pendulum_period, simple_pendulum_period


class SimplePendulumPeriodTests(unittest.TestCase):
    def test_period_matches_nonlinear_small_angle_limit(self):
        period = simple_pendulum_period(length_m=1.0, gravity_mps2=9.80665)
        self.assertAlmostEqual(period, 2.0 * math.pi * math.sqrt(1.0 / 9.80665), places=12)
        exact = nonlinear_pendulum_period(length_m=1.0, theta0_rad=0.01)
        self.assertAlmostEqual(exact["small_angle_period_s"], period, places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            simple_pendulum_period(length_m=0.0)


if __name__ == "__main__":
    unittest.main()
