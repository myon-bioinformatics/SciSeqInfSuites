"""Scientific acceptance of canonical-ensemble energy closed forms."""

import math, unittest

from ssislib.canonical_ensemble_reference import (
    boltzmann_factor,
    canonical_mean_energy,
    canonical_probabilities,
    discrete_partition_function,
    gibbs_free_energy,
    helmholtz_free_energy,
    helmholtz_from_partition,
    thermal_energy,
    two_level_mean_energy,
    two_level_partition_function,
)
from ssislib.exam_science_catalog import vant_hoff_equilibrium
from ssislib.exam_science_common import R_GAS
from ssislib.kinetic_theory_reference import K_BOLTZMANN


class CanonicalEnsembleReferenceTests(unittest.TestCase):
    def test_boltzmann_partition_and_free_energies(self):
        temperature = 300.0
        self.assertAlmostEqual(thermal_energy(temperature), K_BOLTZMANN * temperature, places=30)
        self.assertAlmostEqual(boltzmann_factor(0.0, temperature), 1.0, places=15)
        energies = (0.0, K_BOLTZMANN * temperature)
        partition = discrete_partition_function(energies, temperature)
        self.assertAlmostEqual(partition, 1.0 + math.exp(-1.0), places=12)
        probabilities = canonical_probabilities(energies, temperature)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=12)
        self.assertGreater(probabilities[0], probabilities[1])
        mean = canonical_mean_energy(energies, temperature)
        self.assertAlmostEqual(
            mean,
            probabilities[1] * energies[1],
            places=18,
        )
        self.assertAlmostEqual(
            helmholtz_from_partition(partition, temperature),
            -K_BOLTZMANN * temperature * math.log(partition),
            places=18,
        )
        self.assertAlmostEqual(helmholtz_free_energy(10.0, 2.0, 3.0), 4.0, places=15)
        self.assertAlmostEqual(gibbs_free_energy(-45000.0, 298.15, -120.0), -45000.0 + 298.15 * 120.0, places=9)
        gap = 2.0e-21
        self.assertAlmostEqual(
            two_level_partition_function(gap, temperature),
            discrete_partition_function((0.0, gap), temperature),
            places=15,
        )
        cold = two_level_mean_energy(gap, 1.0)
        self.assertLess(cold, 0.05 * gap)
        exam = vant_hoff_equilibrium()
        self.assertAlmostEqual(
            exam["delta_g0_j_mol"],
            gibbs_free_energy(-45000.0, 298.15, -120.0),
            places=9,
        )
        self.assertAlmostEqual(exam["k_eq"], math.exp(-exam["delta_g0_j_mol"] / (R_GAS * 298.15)), places=12)

    def test_shifted_probabilities_survive_absolute_partition_underflow(self):
        energies = (1.0e-17, 1.0e-17 + 1.0e-21)
        probabilities = canonical_probabilities(energies, 300.0)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=12)
        self.assertGreater(probabilities[0], probabilities[1])
        mean = canonical_mean_energy(energies, 300.0)
        self.assertGreater(mean, energies[0])
        self.assertLess(mean, energies[1])
        with self.assertRaises(ValueError):
            discrete_partition_function(energies, 300.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            thermal_energy(0.0)
        with self.assertRaises(ValueError):
            boltzmann_factor(-1.0e-10, 1.0)
        with self.assertRaises(ValueError):
            discrete_partition_function((), 300.0)
        with self.assertRaises(ValueError):
            two_level_mean_energy(0.0, 300.0)
        with self.assertRaises(ValueError):
            helmholtz_from_partition(0.0, 300.0)


if __name__ == "__main__":
    unittest.main()
