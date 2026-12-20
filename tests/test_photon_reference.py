"""Scientific acceptance of photon energy and momentum closed forms."""

import unittest

from ssislib.exam_science_common import C_LIGHT, H_PLANCK
from ssislib.photon_reference import (
    photon_energy_from_frequency,
    photon_energy_from_wavelength,
    photon_momentum_from_wavelength,
)


class PhotonReferenceTests(unittest.TestCase):
    def test_energy_and_momentum_identities(self):
        wavelength = 500.0e-9
        frequency = C_LIGHT / wavelength
        energy = photon_energy_from_wavelength(wavelength)
        self.assertAlmostEqual(energy, H_PLANCK * C_LIGHT / wavelength, places=30)
        self.assertAlmostEqual(photon_energy_from_frequency(frequency), energy, delta=1e-30)
        momentum = photon_momentum_from_wavelength(wavelength)
        self.assertAlmostEqual(momentum, energy / C_LIGHT, delta=1e-36)
        self.assertAlmostEqual(momentum, H_PLANCK / wavelength, places=36)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            photon_energy_from_frequency(0.0)
        with self.assertRaises(ValueError):
            photon_energy_from_wavelength(-1.0)
        with self.assertRaises(ValueError):
            photon_momentum_from_wavelength(float("nan"))


if __name__ == "__main__":
    unittest.main()
