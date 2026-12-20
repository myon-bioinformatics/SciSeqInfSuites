"""Scientific acceptance of shear-modulus and bulk-modulus closed forms."""

import unittest

from ssislib.elastic_moduli_reference import (
    bulk_modulus,
    isotropic_young_from_bulk,
    isotropic_young_from_shear,
    shear_modulus,
)


class ElasticModuliReferenceTests(unittest.TestCase):
    def test_shear_and_bulk_hand_identity(self):
        self.assertAlmostEqual(shear_modulus(2.0e6, 0.001), 2.0e9, places=4)
        modulus = bulk_modulus(1.0e7, -0.002, 1.0)
        self.assertAlmostEqual(modulus, 5.0e9, places=4)

    def test_compression_gives_positive_bulk_modulus(self):
        compression = bulk_modulus(2.0e6, -0.001, 0.5)
        expansion = bulk_modulus(-2.0e6, 0.001, 0.5)
        self.assertGreater(compression, 0.0)
        self.assertAlmostEqual(compression, expansion, places=6)
        self.assertGreater(shear_modulus(1.0e6, 0.0005), 0.0)
        self.assertAlmostEqual(shear_modulus(-1.0e6, -0.0005), shear_modulus(1.0e6, 0.0005), places=6)

    def test_isotropic_poisson_checks_recover_the_same_young_modulus(self):
        poisson = 0.25
        shear = 8.0e10
        young_from_shear = isotropic_young_from_shear(shear, poisson)
        bulk = young_from_shear / (3.0 * (1.0 - 2.0 * poisson))
        young_from_bulk = isotropic_young_from_bulk(bulk, poisson)
        self.assertAlmostEqual(young_from_shear, young_from_bulk, places=4)
        self.assertAlmostEqual(young_from_shear, 2.0 * shear * (1.0 + poisson), places=4)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            shear_modulus(1.0e6, 0.0)
        with self.assertRaises(ValueError):
            bulk_modulus(1.0e6, 0.0, 1.0)
        with self.assertRaises(ValueError):
            bulk_modulus(1.0e6, -0.01, 0.0)
        with self.assertRaises(ValueError):
            isotropic_young_from_shear(1.0e9, -1.0)
        with self.assertRaises(ValueError):
            isotropic_young_from_bulk(1.0e9, 0.5)
        with self.assertRaises(ValueError):
            shear_modulus(True, 0.01)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bulk_modulus(float("nan"), -0.01, 1.0)


if __name__ == "__main__":
    unittest.main()
