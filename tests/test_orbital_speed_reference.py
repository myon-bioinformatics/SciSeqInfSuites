"""Scientific acceptance of circular-orbit and escape-speed closed forms."""

import math
import unittest

from ssislib.exam_science_catalog import planetary_escape_orbit
from ssislib.exam_science_common import G_GRAV
from ssislib.newton_gravitation_reference import newton_gravitational_pair_energy
from ssislib.orbital_speed_reference import (
    circular_orbit_kinetic_energy,
    circular_orbit_potential_energy,
    circular_orbit_speed,
    circular_orbit_total_energy,
    escape_kinetic_energy,
    escape_speed,
)
from ssislib.work_energy_reference import kinetic_energy


class OrbitalSpeedReferenceTests(unittest.TestCase):
    def test_escape_is_root_two_times_circular(self):
        mass, radius = 5.972e24, 6.371e6
        circular = circular_orbit_speed(mass, radius)
        self.assertAlmostEqual(circular, math.sqrt(G_GRAV * mass / radius), places=9)
        self.assertAlmostEqual(escape_speed(mass, radius), math.sqrt(2.0) * circular, places=9)
        exam = planetary_escape_orbit(central_mass_kg=mass, radius_m=radius)
        self.assertEqual(exam["first_cosmic_mps"], circular)
        self.assertEqual(exam["second_cosmic_mps"], escape_speed(mass, radius))
        orbiter = 1000.0
        potential = circular_orbit_potential_energy(mass, orbiter, radius)
        kinetic = circular_orbit_kinetic_energy(mass, orbiter, radius)
        total = circular_orbit_total_energy(mass, orbiter, radius)
        self.assertEqual(potential, newton_gravitational_pair_energy(mass, orbiter, radius))
        self.assertAlmostEqual(kinetic, kinetic_energy(orbiter, circular), delta=1e-6)
        self.assertAlmostEqual(total, 0.5 * potential, delta=1e-6)
        self.assertAlmostEqual(
            escape_kinetic_energy(mass, orbiter, radius),
            -potential,
            delta=1e-4,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            circular_orbit_speed(1.0, 0.0)
        with self.assertRaises(ValueError):
            escape_speed(0.0, 1.0)
        with self.assertRaises(ValueError):
            circular_orbit_kinetic_energy(1.0, 0.0, 1.0)


if __name__ == "__main__":
    unittest.main()
