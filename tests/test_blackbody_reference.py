"""Scientific acceptance of blackbody closed forms."""

import unittest

from ssislib.blackbody_reference import (
    STEFAN_BOLTZMANN,
    planck_spectral_radiance,
    stefan_boltzmann_exitance,
    stefan_boltzmann_net_power,
    wien_peak_wavelength,
)
from ssislib.exam_science_catalog import planck_blackbody_radiation


class BlackbodyReferenceTests(unittest.TestCase):
    def test_exitance_wien_and_exam_agree(self):
        temperature = 5778.0
        self.assertAlmostEqual(
            stefan_boltzmann_exitance(temperature),
            STEFAN_BOLTZMANN * temperature**4,
            places=6,
        )
        exam = planck_blackbody_radiation(temperature_k=temperature, wavelength_m=5.0e-7)
        self.assertEqual(exam["wien_peak_wavelength_m"], wien_peak_wavelength(temperature))
        self.assertEqual(exam["total_exitance_w_m2"], stefan_boltzmann_exitance(temperature))
        self.assertEqual(
            exam["spectral_radiance_w_m3_sr"],
            planck_spectral_radiance(temperature, 5.0e-7),
        )
        self.assertAlmostEqual(
            stefan_boltzmann_net_power(1.0, 1.0, 300.0, 300.0),
            0.0,
            places=12,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            stefan_boltzmann_exitance(0.0)
        with self.assertRaises(ValueError):
            wien_peak_wavelength(-1.0)
        with self.assertRaises(ValueError):
            stefan_boltzmann_net_power(1.5, 1.0, 300.0, 280.0)


if __name__ == "__main__":
    unittest.main()
