"""Scientific acceptance of de Broglie wavelength closed forms."""

import math
import unittest

from ssislib.de_broglie_reference import (
    de_broglie_wavelength,
    de_broglie_wavelength_from_kinetic_energy,
)
from ssislib.exam_science_common import E_CHARGE, H_PLANCK, M_ELECTRON
from ssislib.exam_science_wave_wien_cantilever import davisson_germer_diffraction


class DeBroglieReferenceTests(unittest.TestCase):
    def test_wavelength_hand_identity(self):
        momentum = 2.0e-24
        self.assertAlmostEqual(
            de_broglie_wavelength(momentum),
            H_PLANCK / momentum,
            places=30,
        )
        mass, kinetic = 9.1093837015e-31, 1.6e-18
        expected = H_PLANCK / math.sqrt(2.0 * mass * kinetic)
        self.assertAlmostEqual(
            de_broglie_wavelength_from_kinetic_energy(mass, kinetic),
            expected,
            places=30,
        )

    def test_larger_momentum_shortens_wavelength(self):
        short = de_broglie_wavelength(4.0e-24)
        long = de_broglie_wavelength(2.0e-24)
        self.assertLess(short, long)
        self.assertGreater(short, 0.0)

    def test_kinetic_form_matches_momentum_form_and_davisson_wavelength(self):
        mass, kinetic = 1.0e-26, 3.2e-21
        momentum = math.sqrt(2.0 * mass * kinetic)
        self.assertAlmostEqual(
            de_broglie_wavelength_from_kinetic_energy(mass, kinetic),
            de_broglie_wavelength(momentum),
            places=30,
        )
        voltage = 54.0
        kinetic_electron = E_CHARGE * voltage
        wavelength = de_broglie_wavelength_from_kinetic_energy(M_ELECTRON, kinetic_electron)
        diffraction = davisson_germer_diffraction(voltage)
        self.assertAlmostEqual(wavelength, diffraction["de_broglie_wavelength_m"], places=20)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            de_broglie_wavelength(0.0)
        with self.assertRaises(ValueError):
            de_broglie_wavelength(-1.0e-24)
        with self.assertRaises(ValueError):
            de_broglie_wavelength_from_kinetic_energy(1.0e-30, 0.0)
        with self.assertRaises(ValueError):
            de_broglie_wavelength_from_kinetic_energy(0.0, 1.0e-18)
        with self.assertRaises(ValueError):
            de_broglie_wavelength(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            de_broglie_wavelength(float("nan"))


if __name__ == "__main__":
    unittest.main()
