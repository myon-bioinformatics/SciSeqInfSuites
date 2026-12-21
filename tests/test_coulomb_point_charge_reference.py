"""Scientific acceptance of SI point-charge electrostatic closed forms."""

import math
import unittest

from ssislib.coulomb_point_charge_reference import (
    charge_potential_energy,
    coulomb_constant,
    coulomb_force,
    coulomb_force_vector,
    electrostatic_pair_energy,
    point_charge_electric_field,
    point_charge_potential,
)
from ssislib.maxwell_vacuum_reference import EPSILON_0


class CoulombPointChargeReferenceTests(unittest.TestCase):
    def test_coulomb_constant_from_epsilon0(self):
        expected = 1.0 / (4.0 * math.pi * EPSILON_0)
        self.assertAlmostEqual(coulomb_constant(), expected, places=6)
        self.assertAlmostEqual(coulomb_constant(), 8.9875517923e9, places=0)

    def test_like_charges_repel_and_opposite_charges_attract(self):
        repulsion = coulomb_force(1.0e-6, 1.0e-6, 1.0)
        attraction = coulomb_force(1.0e-6, -1.0e-6, 1.0)
        self.assertGreater(repulsion, 0.0)
        self.assertLess(attraction, 0.0)
        self.assertAlmostEqual(repulsion, -attraction, places=18)
        self.assertAlmostEqual(repulsion, coulomb_constant() * 1.0e-12, places=15)

    def test_vector_force_matches_signed_scalar_on_the_x_axis(self):
        scalar = coulomb_force(2.0e-6, 3.0e-6, 0.5)
        vector = coulomb_force_vector(2.0e-6, 3.0e-6, (0.5, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(vector[0], scalar, places=12)
        self.assertAlmostEqual(vector[1], 0.0, places=18)
        self.assertAlmostEqual(vector[2], 0.0, places=18)
        opposite = coulomb_force_vector(-2.0e-6, 3.0e-6, (0.5, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertLess(opposite[0], 0.0)

    def test_field_potential_identity(self):
        charge = 4.0e-9
        radius = 0.2
        field = point_charge_electric_field(charge, radius)
        potential = point_charge_potential(charge, radius)
        self.assertAlmostEqual(potential, field * radius, places=12)
        self.assertGreater(point_charge_electric_field(charge, radius), 0.0)
        self.assertLess(point_charge_potential(-charge, radius), 0.0)
        pair = electrostatic_pair_energy(charge, -charge, radius)
        self.assertAlmostEqual(pair, -charge * potential, places=18)
        self.assertAlmostEqual(charge_potential_energy(charge, potential), charge * potential, places=18)
        self.assertLess(pair, 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            coulomb_constant(0.0)
        with self.assertRaises(ValueError):
            coulomb_force(1.0e-6, 1.0e-6, 0.0)
        with self.assertRaises(ValueError):
            coulomb_force(True, 1.0e-6, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            coulomb_force(float("nan"), 1.0e-6, 1.0)
        with self.assertRaises(ValueError):
            coulomb_force_vector(1.0e-6, 1.0e-6, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            coulomb_force_vector(1.0e-6, 1.0e-6, (1.0, 0.0), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            point_charge_electric_field(1.0e-9, -0.1)
        with self.assertRaises(ValueError):
            point_charge_potential(1.0e-9, float("inf"))
        with self.assertRaises(ValueError):
            electrostatic_pair_energy(1.0e-9, 1.0e-9, 0.0)
        with self.assertRaises(ValueError):
            charge_potential_energy(True, 1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
