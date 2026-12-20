"""Scientific acceptance of mechanical work and energy closed forms."""

import math
import unittest

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.work_energy_reference import (
    gravitational_potential_energy,
    kinetic_energy,
    mechanical_power,
    work_constant_force,
)


class WorkEnergyReferenceTests(unittest.TestCase):
    def test_energy_work_and_power_hand_identity(self):
        self.assertAlmostEqual(kinetic_energy(2.0, 3.0), 9.0, places=15)
        self.assertAlmostEqual(kinetic_energy(2.0, -3.0), 9.0, places=15)
        self.assertAlmostEqual(
            gravitational_potential_energy(2.0, 4.0),
            2.0 * STANDARD_GRAVITY_MPS2 * 4.0,
            places=12,
        )
        self.assertAlmostEqual(work_constant_force(10.0, 2.0, 0.0), 20.0, places=15)
        self.assertAlmostEqual(work_constant_force(10.0, 2.0, math.pi), -20.0, places=12)
        self.assertAlmostEqual(mechanical_power(10.0, 3.0, 0.0), 30.0, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            kinetic_energy(0.0, 1.0)
        with self.assertRaises(ValueError):
            gravitational_potential_energy(1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            work_constant_force(1.0, 1.0, float("inf"))


if __name__ == "__main__":
    unittest.main()
