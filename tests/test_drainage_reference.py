import math, unittest

from ssislib.drainage_reference import (
    poiseuille_head, torricelli_empty_time, torricelli_head,
)


class DrainageReferenceTests(unittest.TestCase):
    def test_poiseuille_landmarks(self):
        self.assertEqual(poiseuille_head(2, 0, 3), 2)
        self.assertAlmostEqual(poiseuille_head(2, 3 * math.log(2), 3), 1)
        self.assertAlmostEqual(poiseuille_head(2, 3, 3), 2 / math.e)
        self.assertEqual(poiseuille_head(0, 100, 1), 0)

    def test_torricelli_landmarks(self):
        args = (2, 1, 0.5, 4)
        duration = torricelli_empty_time(2, *args)
        self.assertAlmostEqual(duration, 4)
        self.assertEqual(torricelli_head(2, 0, *args), 2)
        self.assertAlmostEqual(torricelli_head(2, duration / 2, *args), 0.5)
        self.assertEqual(torricelli_head(2, duration, *args), 0)
        self.assertEqual(torricelli_head(2, duration * 2, *args), 0)
        self.assertEqual(torricelli_empty_time(0, *args), 0)
        self.assertEqual(torricelli_head(0, 0, *args), 0)

    def test_real_fixture_boundary_and_monotonicity(self):
        args = (0.01, math.pi * 0.002**2, 0.61)
        duration = torricelli_empty_time(0.3, *args)
        values = [torricelli_head(0.3, duration * i / 20, *args) for i in range(21)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(torricelli_head(0.3, duration, *args), 0)
        self.assertGreater(torricelli_head(0.3, math.nextafter(duration, 0), *args), 0)

    def test_governing_equations_by_finite_difference(self):
        t, eps = 0.8, 1e-5
        h = poiseuille_head(2, t, 3)
        slope = (poiseuille_head(2, t+eps, 3)-poiseuille_head(2, t-eps, 3))/(2*eps)
        self.assertAlmostEqual(slope, -h/3, places=8)
        args = (2, 1, 0.5, 4)
        h = torricelli_head(2, t, *args)
        slope = (torricelli_head(2, t+eps, *args)-torricelli_head(2, t-eps, *args))/(2*eps)
        self.assertAlmostEqual(slope, -(0.5/2)*math.sqrt(2*4*h), places=8)

    def test_scaling_of_area_and_gravity(self):
        args = (2, 1, 0.5, 4)
        self.assertAlmostEqual(torricelli_empty_time(2, 20, 1, 0.5, 4),
                               10*torricelli_empty_time(2, *args))
        self.assertAlmostEqual(torricelli_empty_time(2, 2, 1, 0.5, 16),
                               torricelli_empty_time(2, *args)/2)
        self.assertAlmostEqual(torricelli_head(8, 1, 32, 16, 0.5, 16),
                               4*torricelli_head(2, 1, *args))

    def test_invalid_and_unrepresentable_inputs(self):
        for args in ((-1, 0, 1), (1, -1, 1), (1, 0, 0),
                     (1, math.inf, 1), (True, 0, 1), (1, 0, 10**1000)):
            with self.assertRaises(ValueError):
                poiseuille_head(*args)
        for args in ((-1, 1, 1, 1, 1), (1, 0, 1, 1, 1),
                     (1, 1, 0, 1, 1), (1, 1, 1, 0, 1),
                     (1, 1, 1, 1, 0), (1, 1, 1, 1, math.nan),
                     (1, 1e308, 1e-308, 1, 1)):
            with self.assertRaises(ValueError):
                torricelli_empty_time(*args)
        with self.assertRaises(ValueError):
            torricelli_head(1, -1, 1, 1, 1)
