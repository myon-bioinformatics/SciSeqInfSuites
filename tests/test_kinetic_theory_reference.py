"""Scientific acceptance of kinetic-theory closed forms."""

import math
import unittest

from ssislib.exam_science_common import R_GAS
from ssislib.kinetic_theory_reference import (
    K_BOLTZMANN,
    avogadro_number,
    mean_molecular_translational_energy,
    molar_mean_translational_energy,
    rms_speed,
)


class KineticTheoryReferenceTests(unittest.TestCase):
    def test_rms_and_mean_energy_hand_identity(self):
        temperature, molar_mass = 300.0, 0.028
        expected_speed = math.sqrt(3.0 * R_GAS * temperature / molar_mass)
        self.assertAlmostEqual(rms_speed(temperature, molar_mass), expected_speed, places=12)
        self.assertAlmostEqual(
            mean_molecular_translational_energy(temperature),
            1.5 * K_BOLTZMANN * temperature,
            places=30,
        )
        self.assertAlmostEqual(
            molar_mean_translational_energy(temperature),
            1.5 * R_GAS * temperature,
            places=12,
        )

    def test_hotter_gas_has_larger_rms_speed_and_mean_energy(self):
        self.assertGreater(rms_speed(400.0, 0.028), rms_speed(300.0, 0.028))
        self.assertGreater(
            mean_molecular_translational_energy(400.0),
            mean_molecular_translational_energy(300.0),
        )
        self.assertGreater(rms_speed(300.0, 0.028), 0.0)

    def test_molar_mean_equals_avogadro_times_molecular_mean(self):
        temperature = 273.15
        n_a = avogadro_number()
        self.assertAlmostEqual(n_a, R_GAS / K_BOLTZMANN, places=12)
        self.assertAlmostEqual(n_a / 6.02214076e23, 1.0, places=6)
        molecular = mean_molecular_translational_energy(temperature)
        molar = molar_mean_translational_energy(temperature)
        self.assertAlmostEqual(molar, n_a * molecular, places=8)
        molar_mass = 0.032
        speed = rms_speed(temperature, molar_mass)
        self.assertAlmostEqual(0.5 * molar_mass * speed * speed, molar, places=8)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            rms_speed(0.0, 0.028)
        with self.assertRaises(ValueError):
            rms_speed(300.0, 0.0)
        with self.assertRaises(ValueError):
            mean_molecular_translational_energy(-1.0)
        with self.assertRaises(ValueError):
            molar_mean_translational_energy(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            rms_speed(float("nan"), 0.028)


if __name__ == "__main__":
    unittest.main()
