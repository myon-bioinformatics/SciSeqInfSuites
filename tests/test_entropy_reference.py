"""Scientific acceptance of reversible entropy closed forms."""

import math
import unittest

from ssislib.entropy_reference import ideal_gas_entropy_change, reversible_entropy_change
from ssislib.exam_science_common import R_GAS


class EntropyReferenceTests(unittest.TestCase):
    def test_reversible_and_ideal_gas_entropy(self):
        self.assertAlmostEqual(reversible_entropy_change(300.0, 300.0), 1.0, places=15)
        isothermal = ideal_gas_entropy_change(1.0, 12.5, 300.0, 300.0, 0.02, 0.04)
        self.assertAlmostEqual(isothermal, R_GAS * math.log(2.0), places=12)
        isochoric = ideal_gas_entropy_change(2.0, 12.5, 300.0, 600.0, 0.02, 0.02)
        self.assertAlmostEqual(isochoric, 2.0 * 12.5 * math.log(2.0), places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            reversible_entropy_change(1.0, 0.0)
        with self.assertRaises(ValueError):
            ideal_gas_entropy_change(1.0, 12.5, 300.0, 300.0, 0.02, 0.0)


if __name__ == "__main__":
    unittest.main()
