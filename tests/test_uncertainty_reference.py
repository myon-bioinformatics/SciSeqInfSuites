"""Scientific acceptance of Heisenberg uncertainty closed forms."""

import math
import unittest

from ssislib.exam_science_common import H_PLANCK
from ssislib.uncertainty_reference import (
    minimum_momentum_uncertainty,
    reduced_planck_constant,
    uncertainty_product_bound,
)


class UncertaintyReferenceTests(unittest.TestCase):
    def test_minimum_product(self):
        hbar = H_PLANCK / (2.0 * math.pi)
        self.assertAlmostEqual(reduced_planck_constant(), hbar, places=40)
        self.assertAlmostEqual(uncertainty_product_bound(), hbar / 2.0, places=40)
        delta_x = 1.0e-10
        delta_p = minimum_momentum_uncertainty(delta_x)
        self.assertAlmostEqual(delta_x * delta_p, hbar / 2.0, delta=1e-40)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            minimum_momentum_uncertainty(0.0)
        with self.assertRaises(ValueError):
            minimum_momentum_uncertainty(-1.0e-10)


if __name__ == "__main__":
    unittest.main()
