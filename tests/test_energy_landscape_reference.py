"""Scientific acceptance of energy-landscape closed forms."""

import unittest

from ssislib.canonical_ensemble_reference import boltzmann_factor
from ssislib.energy_landscape_reference import (
    double_well_barrier_j,
    double_well_potential,
    lennard_jones_minimum_separation,
    lennard_jones_potential,
    morse_potential,
)


class EnergyLandscapeReferenceTests(unittest.TestCase):
    def test_well_minima_and_barrier(self):
        sigma = 3.0e-10
        epsilon = 1.5e-21
        minimum = lennard_jones_minimum_separation(sigma)
        self.assertAlmostEqual(
            lennard_jones_potential(minimum, epsilon, sigma),
            -epsilon,
            delta=1e-30,
        )
        self.assertEqual(lennard_jones_potential(sigma, epsilon, sigma), 0.0)
        self.assertGreater(lennard_jones_potential(0.9 * sigma, epsilon, sigma), 0.0)
        depth = 2.0e-19
        equilibrium = 1.2e-10
        self.assertAlmostEqual(morse_potential(equilibrium, depth, 2.0e10, equilibrium), -depth, places=18)
        self.assertGreater(morse_potential(4.0e-10, depth, 2.0e10, equilibrium), -depth)
        quartic = 4.0e20
        offset = 1.0e-10
        self.assertEqual(double_well_potential(offset, quartic, offset), 0.0)
        self.assertEqual(double_well_potential(-offset, quartic, offset), 0.0)
        barrier = double_well_barrier_j(quartic, offset)
        self.assertAlmostEqual(barrier, quartic * offset**4, places=18)
        self.assertLess(boltzmann_factor(barrier, 300.0), 1.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            lennard_jones_potential(0.0, 1.0e-21, 3.0e-10)
        with self.assertRaises(ValueError):
            morse_potential(1.0e-10, 0.0, 1.0e10, 1.0e-10)
        with self.assertRaises(ValueError):
            double_well_potential(0.0, 1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
