"""Scientific acceptance of the standalone Ritter reference, without FFSS."""

import math
import unittest

from ssislib.shallow_water_reference import ritter_depth, ritter_isoline_speed


class RitterReferenceTests(unittest.TestCase):
    def test_initial_step_and_exact_profile_landmarks(self):
        # g=4,h0=9 gives c0=6; the fan at t=2 spans [-12,24].
        for x, expected in ((-1, 9), (0, 0), (1, 0)):
            with self.subTest(initial_x=x):
                self.assertEqual(ritter_depth(x, 0, 9, 4), expected)
        for x, expected in ((-24, 9), (-12, 9), (0, 4), (6, 2.25),
                            (12, 1), (24, 0), (30, 0)):
            with self.subTest(x=x):
                self.assertEqual(ritter_depth(x, 2, 9, 4), expected)

    def test_signed_contours_and_depth_agree(self):
        # Independent exact landmarks, including the two edge conventions.
        for fraction, expected in ((0, 12), (1/16, 7.5), (1/4, 3),
                                   (4/9, 0), (1, -6)):
            with self.subTest(fraction=fraction):
                speed = ritter_isoline_speed(fraction, 9, 4)
                self.assertEqual(speed, expected)
                self.assertAlmostEqual(ritter_depth(speed * 2, 2, 9, 4),
                                       fraction * 9, places=13)

    def test_similarity_and_consistent_unit_scaling(self):
        for time_scale in (0.125, 1, 16):
            with self.subTest(time_scale=time_scale):
                self.assertEqual(ritter_depth(6 * time_scale, 2 * time_scale, 9, 4),
                                 2.25)
        # Metres/seconds -> centimetres/milliseconds: g scales as L/T^2.
        self.assertAlmostEqual(ritter_depth(600, 2000, 900, 0.0004), 225)
        self.assertAlmostEqual(ritter_isoline_speed(1/4, 900, 0.0004), 0.3)

    def test_mass_balance_across_the_expanding_fan(self):
        # Simpson integrates the quadratic fan exactly. Its water volume
        # per channel width equals the initial reservoir slice [-c0*t,0].
        for h0, g, t in ((9, 4, 2), (2, 9.80665, 3), (0.25, 16, 0.5)):
            with self.subTest(h0=h0, g=g, t=t):
                length = math.sqrt(g * h0) * t
                integral = length / 2 * math.fsum((
                    ritter_depth(-length, t, h0, g),
                    4 * ritter_depth(length / 2, t, h0, g),
                    ritter_depth(2 * length, t, h0, g),
                ))
                self.assertTrue(math.isclose(integral, h0 * length,
                                             rel_tol=2e-15, abs_tol=1e-15))

    def test_profile_is_bounded_and_monotone(self):
        depths = [ritter_depth(x / 4, 2, 9, 4) for x in range(-60, 109)]
        self.assertTrue(all(0 <= value <= 9 for value in depths))
        self.assertTrue(all(a >= b for a, b in zip(depths, depths[1:])))

    def test_invalid_numbers_and_physical_domains(self):
        bad = (True, False, None, "1", 1j, float("nan"), float("inf"),
               -float("inf"), 10**1000)
        for index in range(4):
            for value in bad:
                args = [0, 1, 9, 4]
                args[index] = value
                with self.subTest(api="depth", index=index, value=repr(value)):
                    with self.assertRaises(ValueError):
                        ritter_depth(*args)
        for index in range(3):
            for value in bad:
                args = [0.5, 9, 4]
                args[index] = value
                with self.subTest(api="speed", index=index, value=repr(value)):
                    with self.assertRaises(ValueError):
                        ritter_isoline_speed(*args)
        for args in ((0, -1, 9, 4), (0, 1, 0, 4), (0, 1, -1, 4),
                     (0, 1, 9, 0), (0, 1, 9, -1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    ritter_depth(*args)
        for args in ((-0.01, 9, 4), (1.01, 9, 4), (0.5, 0, 4),
                     (0.5, -1, 4), (0.5, 9, 0), (0.5, 9, -1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    ritter_isoline_speed(*args)

    def test_extreme_scales_fail_explicitly_or_remain_finite(self):
        for args in ((0, 1e308, 1e308, 1e308), (0, 0.5, 5e-324, 5e-324)):
            with self.subTest(args=args):
                with self.assertRaisesRegex(ValueError, "wave scale"):
                    ritter_depth(*args)
        with self.assertRaisesRegex(ValueError, "isoline speed"):
            ritter_isoline_speed(0, 1.7e308, 1.7e308)
        # The mathematical answer is representable even when g*h0 is not.
        self.assertTrue(math.isclose(ritter_depth(0, 1, 1e300, 1e300),
                                     4e300 / 9, rel_tol=2e-15))
        self.assertEqual(ritter_depth(1e308, 1, 1e-200, 1e-200), 0)
        self.assertEqual(ritter_depth(-1e308, 1, 1e-200, 1e-200), 1e-200)


if __name__ == "__main__":
    unittest.main()
