"""Scientific acceptance of Young's-modulus closed forms."""

import unittest

from ssislib.poisson_ratio_reference import engineering_strain
from ssislib.young_modulus_reference import (
    axial_extension,
    axial_strain_energy,
    engineering_stress,
    strain_energy_density_from_strain,
    strain_energy_density_from_stress,
    young_modulus,
    young_modulus_from_extension,
)


class YoungModulusReferenceTests(unittest.TestCase):
    def test_stress_and_modulus_hand_identity(self):
        stress = engineering_stress(1000.0, 1.0e-4)
        self.assertAlmostEqual(stress, 1.0e7, places=8)
        strain = engineering_strain(0.001, 2.0)
        self.assertAlmostEqual(strain, 0.0005, places=15)
        self.assertAlmostEqual(young_modulus(stress, strain) / 2.0e10, 1.0, places=12)

    def test_tension_and_compression_signs(self):
        self.assertGreater(engineering_stress(50.0, 0.01), 0.0)
        self.assertLess(engineering_stress(-50.0, 0.01), 0.0)
        tension_e = young_modulus(1.0e7, 0.0005)
        compression_e = young_modulus(-1.0e7, -0.0005)
        self.assertGreater(tension_e, 0.0)
        self.assertAlmostEqual(tension_e, compression_e, places=6)
        self.assertGreater(axial_extension(100.0, 1.0, 1.0e-4, 2.0e11), 0.0)
        self.assertLess(axial_extension(-100.0, 1.0, 1.0e-4, 2.0e11), 0.0)

    def test_extension_matches_stress_over_strain(self):
        force, length, area, modulus = 800.0, 1.5, 2.0e-4, 1.0e11
        delta = axial_extension(force, length, area, modulus)
        recovered = young_modulus_from_extension(force, area, delta, length)
        self.assertAlmostEqual(recovered / modulus, 1.0, places=12)
        stress = engineering_stress(force, area)
        strain = engineering_strain(delta, length)
        self.assertAlmostEqual(young_modulus(stress, strain) / modulus, 1.0, places=12)
        self.assertAlmostEqual(delta, force * length / (area * modulus), places=15)
        energy = axial_strain_energy(force, delta)
        density = strain_energy_density_from_strain(modulus, strain)
        self.assertAlmostEqual(energy, 0.5 * force * delta, places=15)
        self.assertAlmostEqual(density, strain_energy_density_from_stress(stress, modulus), places=9)
        self.assertAlmostEqual(energy, density * area * length, places=9)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            engineering_stress(10.0, 0.0)
        with self.assertRaises(ValueError):
            young_modulus(1.0e6, 0.0)
        with self.assertRaises(ValueError):
            young_modulus(float("nan"), 0.01)
        with self.assertRaises(ValueError):
            young_modulus_from_extension(10.0, 0.01, 0.0, 1.0)
        with self.assertRaises(ValueError):
            axial_extension(10.0, 1.0, 0.01, 0.0)
        with self.assertRaises(ValueError):
            axial_extension(True, 1.0, 0.01, 1.0e9)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            strain_energy_density_from_stress(1.0e6, 0.0)
        with self.assertRaises(ValueError):
            strain_energy_density_from_strain(-1.0, 0.01)
        with self.assertRaises(ValueError):
            engineering_strain(0.01, 0.0)


if __name__ == "__main__":
    unittest.main()
