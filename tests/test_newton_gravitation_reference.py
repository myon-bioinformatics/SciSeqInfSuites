"""Scientific acceptance of Newtonian gravitation closed forms."""

import unittest

from ssislib.exam_science_common import G_GRAV
from ssislib.newton_gravitation_reference import (
    newton_gravitational_binding_energy,
    newton_gravitational_field,
    newton_gravitational_force,
    newton_gravitational_pair_energy,
    newton_gravitational_potential,
)


class NewtonGravitationReferenceTests(unittest.TestCase):
    def test_force_field_potential_hand_identity(self):
        mass1, mass2, radius = 2.0, 3.0, 4.0
        force = newton_gravitational_force(mass1, mass2, radius)
        self.assertAlmostEqual(force, G_GRAV * mass1 * mass2 / (radius * radius), places=20)
        field = newton_gravitational_field(mass1, radius)
        self.assertAlmostEqual(field, G_GRAV * mass1 / (radius * radius), places=20)
        potential = newton_gravitational_potential(mass1, radius)
        self.assertAlmostEqual(potential, -G_GRAV * mass1 / radius, places=20)

    def test_attraction_magnitude_and_negative_potential(self):
        self.assertGreater(newton_gravitational_force(1.0, 1.0, 1.0), 0.0)
        self.assertGreater(newton_gravitational_field(5.0, 2.0), 0.0)
        self.assertLess(newton_gravitational_potential(5.0, 2.0), 0.0)
        nearer = newton_gravitational_potential(5.0, 1.0)
        farther = newton_gravitational_potential(5.0, 4.0)
        self.assertLess(nearer, farther)

    def test_force_equals_test_mass_times_field_and_potential_identity(self):
        source, test, radius = 6.0e24, 2.0, 6.4e6
        force = newton_gravitational_force(source, test, radius)
        field = newton_gravitational_field(source, radius)
        potential = newton_gravitational_potential(source, radius)
        self.assertAlmostEqual(force, test * field, delta=1e-12)
        self.assertAlmostEqual(potential, -field * radius, delta=1e-8)
        pair = newton_gravitational_pair_energy(source, test, radius)
        self.assertAlmostEqual(pair, test * potential, delta=1e-8)
        self.assertAlmostEqual(
            newton_gravitational_binding_energy(source, test, radius),
            -pair,
            delta=1e-8,
        )
        self.assertLess(pair, 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            newton_gravitational_force(1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            newton_gravitational_force(-1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            newton_gravitational_field(1.0, -2.0)
        with self.assertRaises(ValueError):
            newton_gravitational_potential(True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            newton_gravitational_force(1.0, 1.0, float("nan"))
        with self.assertRaises(ValueError):
            newton_gravitational_pair_energy(1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            newton_gravitational_binding_energy(-1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            newton_gravitational_field(1.0, 1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
