"""Scientific acceptance of Gauss symmetry closed forms."""

import math
import unittest

from ssislib.gauss_symmetry_reference import (
    infinite_line_charge_field,
    infinite_sheet_electric_field,
)
from ssislib.maxwell_vacuum_reference import EPSILON_0


class GaussSymmetryReferenceTests(unittest.TestCase):
    def test_line_and_sheet_hand_identity(self):
        density = 2.0e-9
        radius = 0.05
        expected = density / (2.0 * math.pi * EPSILON_0 * radius)
        self.assertAlmostEqual(infinite_line_charge_field(density, radius), expected, delta=1e-6)
        sheet = infinite_sheet_electric_field(4.0 * EPSILON_0)
        self.assertAlmostEqual(sheet, 2.0, places=12)
        self.assertAlmostEqual(
            infinite_sheet_electric_field(-4.0 * EPSILON_0),
            -2.0,
            places=12,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            infinite_line_charge_field(1.0e-9, 0.0)
        with self.assertRaises(ValueError):
            infinite_line_charge_field(1.0e-9, 0.1, epsilon0=0.0)
        with self.assertRaises(ValueError):
            infinite_sheet_electric_field(float("inf"))


if __name__ == "__main__":
    unittest.main()
