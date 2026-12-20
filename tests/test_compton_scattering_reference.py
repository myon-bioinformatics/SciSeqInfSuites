"""Scientific acceptance of Compton scattering closed forms."""

import unittest

from ssislib.compton_scattering_reference import (
    compton_scattering_state,
    compton_wavelength,
    compton_wavelength_shift,
)
from ssislib.exam_science_catalog import compton_scattering


class ComptonScatteringReferenceTests(unittest.TestCase):
    def test_shift_and_exam_agree(self):
        self.assertAlmostEqual(compton_wavelength_shift(0.0), 0.0, places=18)
        self.assertAlmostEqual(compton_wavelength_shift(180.0), 2.0 * compton_wavelength(), places=18)
        state = compton_scattering_state(1.0e-10, 90.0)
        exam = compton_scattering(wavelength_m=1.0e-10, angle_deg=90.0)
        self.assertEqual(exam, state)
        self.assertGreater(state["recoil_electron_energy_j"], 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            compton_wavelength_shift(181.0)
        with self.assertRaises(ValueError):
            compton_scattering_state(0.0, 90.0)


if __name__ == "__main__":
    unittest.main()
