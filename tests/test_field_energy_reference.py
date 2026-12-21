"""Scientific acceptance of electromagnetic field-energy closed forms."""

import math, unittest

from ssislib.field_energy_reference import (
    electric_dipole_energy,
    electric_energy_density,
    magnetic_dipole_energy,
    magnetic_energy_density,
    uniform_field_energy,
)
from ssislib.maxwell_vacuum_reference import EPSILON_0, MU_0


class FieldEnergyReferenceTests(unittest.TestCase):
    def test_densities_volume_and_dipole_alignment(self):
        electric = electric_energy_density(100.0)
        magnetic = magnetic_energy_density(0.5)
        self.assertAlmostEqual(electric, 0.5 * EPSILON_0 * 100.0 * 100.0, places=18)
        self.assertAlmostEqual(magnetic, 0.25 / (2.0 * MU_0), places=6)
        self.assertAlmostEqual(uniform_field_energy(electric, 0.02), electric * 0.02, places=18)
        self.assertLess(electric_dipole_energy(1.0e-12, 100.0, 0.0), 0.0)
        self.assertAlmostEqual(electric_dipole_energy(1.0e-12, 100.0, math.pi), 1.0e-10, places=18)
        self.assertLess(magnetic_dipole_energy(2.0, 0.5, 0.0), 0.0)
        self.assertAlmostEqual(
            magnetic_dipole_energy(2.0, 0.5, math.pi / 2.0),
            0.0,
            places=15,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            electric_energy_density(1.0, 0.0)
        with self.assertRaises(ValueError):
            magnetic_energy_density(1.0, -1.0)
        with self.assertRaises(ValueError):
            uniform_field_energy(-1.0, 1.0)
        with self.assertRaises(ValueError):
            electric_dipole_energy(1.0, 1.0, float("nan"))
        with self.assertRaises(ValueError):
            magnetic_dipole_energy(True, 1.0, 0.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
