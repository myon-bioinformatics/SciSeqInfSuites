"""Scientific acceptance of circular-orbit and escape-speed closed forms."""

import math
import unittest

from ssislib.exam_science_catalog import planetary_escape_orbit
from ssislib.exam_science_common import G_GRAV
from ssislib.orbital_speed_reference import circular_orbit_speed, escape_speed


class OrbitalSpeedReferenceTests(unittest.TestCase):
    def test_escape_is_root_two_times_circular(self):
        mass, radius = 5.972e24, 6.371e6
        circular = circular_orbit_speed(mass, radius)
        self.assertAlmostEqual(circular, math.sqrt(G_GRAV * mass / radius), places=9)
        self.assertAlmostEqual(escape_speed(mass, radius), math.sqrt(2.0) * circular, places=9)
        exam = planetary_escape_orbit(central_mass_kg=mass, radius_m=radius)
        self.assertEqual(exam["first_cosmic_mps"], circular)
        self.assertEqual(exam["second_cosmic_mps"], escape_speed(mass, radius))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            circular_orbit_speed(1.0, 0.0)
        with self.assertRaises(ValueError):
            escape_speed(0.0, 1.0)


if __name__ == "__main__":
    unittest.main()
