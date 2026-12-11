import math
import unittest

from ssislib import pendulum_wall_reference as pwr


class PendulumWallReferenceTests(unittest.TestCase):
    def test_string_apex_restitution_and_rod_impulse(self):
        # Classic 2001 UTokyo Physics Q1 case: theta0 = pi/2, theta = pi/6 -> e = 2/3.
        e = pwr.string_apex_restitution(math.pi / 2, math.pi / 6)
        self.assertAlmostEqual(e, 2.0 / 3.0, places=12)
        traj = pwr.string_post_impact_trajectory(length=1.5, theta0=math.pi / 2, theta=math.pi / 6, e=e, g=9.8)
        self.assertAlmostEqual(traj["x_apex"], 0.0, places=12)

        res = pwr.rod_elastic_impulse(m=1.0, length=1.0, theta0=math.pi / 2, theta=math.pi / 6, g=9.8)
        self.assertAlmostEqual(res["wall_impulse"] * math.cos(math.pi / 6), res["total_impulse"], places=12)
        self.assertAlmostEqual(res["wall_impulse"] * math.sin(math.pi / 6), res["rod_impulse"], places=12)
        inelastic = pwr.rod_impulse(m=1.0, length=1.0, theta0=2.0 * math.pi / 3, theta=math.pi / 6, e=0.5, g=9.8)
        self.assertAlmostEqual(inelastic["total_impulse"], 1.5 * 1.0 * inelastic["v0"], places=12)

    def test_rejects_unreachable_or_invalid_angles(self):
        with self.assertRaises(ValueError):
            pwr.string_apex_restitution(math.pi / 6, math.pi / 3)
        with self.assertRaises(ValueError):
            pwr.impact_speed(1.0, math.pi / 2, math.pi / 2)
        with self.assertRaises(ValueError):
            pwr.rod_elastic_impulse(0.0, 1.0, math.pi / 2, math.pi / 6)
        with self.assertRaises(ValueError):
            pwr.rod_impulse(1.0, 1.0, math.pi / 2, math.pi / 6, e=1.5)


if __name__ == "__main__":
    unittest.main()
