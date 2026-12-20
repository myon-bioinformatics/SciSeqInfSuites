"""Scientific acceptance of ideal-gas sound-speed closed forms."""

import math
import unittest

from ssislib.exam_science_common import R_GAS
from ssislib.sound_speed_reference import (
    ideal_gas_mass_density,
    sound_speed_from_density,
    sound_speed_from_molar_mass,
)


class SoundSpeedReferenceTests(unittest.TestCase):
    def test_molar_form_hand_identity(self):
        gamma, temperature, molar_mass = 1.4, 300.0, 0.02897
        expected = math.sqrt(gamma * R_GAS * temperature / molar_mass)
        self.assertAlmostEqual(
            sound_speed_from_molar_mass(gamma, temperature, molar_mass),
            expected,
            places=12,
        )

    def test_density_form_is_positive_wave_speed(self):
        speed = sound_speed_from_density(1.4, 101325.0, 1.2)
        self.assertGreater(speed, 0.0)
        self.assertAlmostEqual(speed, math.sqrt(1.4 * 101325.0 / 1.2), places=12)

    def test_two_forms_agree_for_ideal_gas_density(self):
        gamma, temperature, molar_mass, pressure = 1.4, 293.15, 0.02897, 101325.0
        density = ideal_gas_mass_density(pressure, molar_mass, temperature)
        self.assertAlmostEqual(
            density,
            pressure * molar_mass / (R_GAS * temperature),
            places=12,
        )
        molar_speed = sound_speed_from_molar_mass(gamma, temperature, molar_mass)
        density_speed = sound_speed_from_density(gamma, pressure, density)
        self.assertAlmostEqual(molar_speed, density_speed, places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            sound_speed_from_molar_mass(1.0, 300.0, 0.029)
        with self.assertRaises(ValueError):
            sound_speed_from_molar_mass(1.4, 0.0, 0.029)
        with self.assertRaises(ValueError):
            sound_speed_from_molar_mass(1.4, 300.0, -0.029)
        with self.assertRaises(ValueError):
            sound_speed_from_density(1.4, 101325.0, 0.0)
        with self.assertRaises(ValueError):
            sound_speed_from_density(True, 101325.0, 1.2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ideal_gas_mass_density(float("nan"), 0.029, 300.0)


if __name__ == "__main__":
    unittest.main()
