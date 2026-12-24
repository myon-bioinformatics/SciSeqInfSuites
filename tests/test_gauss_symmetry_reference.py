"""Scientific acceptance of Gauss symmetry closed forms."""

import math
import unittest

from ssislib.gauss_symmetry_reference import (
    infinite_line_charge_field,
    infinite_line_charge_potential_difference,
    infinite_sheet_electric_field,
    opposite_line_pair_field,
    opposite_line_pair_potential,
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

    def test_line_potential_is_the_integral_of_the_existing_field(self):
        density = 2.0e-9
        near, far = 0.05, 0.20
        delta = infinite_line_charge_potential_difference(density, far, near)
        expected = -(density / (2.0 * math.pi * EPSILON_0)) * math.log(far / near)
        self.assertAlmostEqual(delta, expected, delta=1e-6)
        self.assertLess(delta, 0.0)
        field = infinite_line_charge_field(density, near)
        self.assertAlmostEqual(
            infinite_line_charge_potential_difference(density, near, near),
            0.0,
            places=12,
        )
        self.assertGreater(field, 0.0)

    def test_opposite_pair_equipotential_is_a_constant_distance_ratio(self):
        density = 1.0e-9
        # Circle of Apollonius for PA/PB = 2 about A=(-1,0), B=(1,0).
        centre, radius = 5.0 / 3.0, 4.0 / 3.0
        potentials = []
        ratios = []
        for index in range(8):
            angle = 2.0 * math.pi * index / 8.0
            x = centre + radius * math.cos(angle)
            y = radius * math.sin(angle)
            ratios.append(math.hypot(x + 1.0, y) / math.hypot(x - 1.0, y))
            potentials.append(
                opposite_line_pair_potential(
                    x, y, half_separation_m=1.0, linear_density_c_per_m=density
                )
            )
        self.assertLess(max(ratios) - min(ratios), 1e-12)
        self.assertLess(max(potentials) - min(potentials), 1e-9)
        midplane = opposite_line_pair_potential(0.0, 0.4, linear_density_c_per_m=density)
        self.assertAlmostEqual(midplane, 0.0, places=9)

    def test_pair_field_is_orthogonal_to_the_equipotential_circle(self):
        centre, radius = 5.0 / 3.0, 4.0 / 3.0
        x = centre + radius
        y = 0.0
        field_x, field_y = opposite_line_pair_field(x, y)
        tangent_x, tangent_y = 0.0, 1.0
        self.assertAlmostEqual(field_x * tangent_x + field_y * tangent_y, 0.0, places=9)
        step = 1e-6
        numeric_x = -(
            opposite_line_pair_potential(x + step, y)
            - opposite_line_pair_potential(x - step, y)
        ) / (2.0 * step)
        self.assertAlmostEqual(field_x, numeric_x, delta=1e-4)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            infinite_line_charge_field(1.0e-9, 0.0)
        with self.assertRaises(ValueError):
            infinite_line_charge_field(1.0e-9, 0.1, epsilon0=0.0)
        with self.assertRaises(ValueError):
            infinite_sheet_electric_field(float("inf"))
        with self.assertRaises(ValueError):
            infinite_line_charge_potential_difference(1.0e-9, 0.1, 0.0)
        with self.assertRaises(ValueError):
            opposite_line_pair_potential(-1.0, 0.0, half_separation_m=1.0)
        with self.assertRaises(ValueError):
            opposite_line_pair_field(1.0, 0.0, half_separation_m=1.0)


if __name__ == "__main__":
    unittest.main()
