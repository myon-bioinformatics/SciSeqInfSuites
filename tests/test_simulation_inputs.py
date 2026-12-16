import unittest
from fractions import Fraction

from ssislib.simulation_inputs import sample_indices, validate_finite, validate_positive_int


class SimulationInputTests(unittest.TestCase):
    def test_exact_grid_and_ties(self):
        for steps in (*range(24), 239, 8159, 2**54 + 3):
            for n in range(2, 18):
                ratios = [Fraction(i * steps, n - 1) for i in range(n)]
                self.assertEqual(sample_indices(steps, n), {round(x) for x in ratios})
                self.assertEqual(sample_indices(steps, n, ties="up"),
                                 {int(x + Fraction(1, 2)) for x in ratios})

    def test_empty_last_and_invalid(self):
        self.assertEqual(sample_indices(8, 0), set())
        self.assertEqual(sample_indices(8, 1), {8})
        for bad in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                sample_indices(bad, 1)
            with self.assertRaises(ValueError):
                sample_indices(1, bad)
        with self.assertRaises(ValueError):
            sample_indices(3, 2, ties="down")
        with self.assertRaises(ValueError):
            validate_positive_int(0, "steps")
        for bad in (None, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                validate_finite(bad, "value")
