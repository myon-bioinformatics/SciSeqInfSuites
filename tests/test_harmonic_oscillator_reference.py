"""Scientific acceptance of quantum harmonic-oscillator energy closed forms."""

import unittest

from ssislib.exam_science_catalog import diatomic_harmonic_vibrations
from ssislib.exam_science_common import E_CHARGE, H_PLANCK
from ssislib.harmonic_oscillator_reference import (
    harmonic_oscillator_energy,
    harmonic_oscillator_thermal_energy,
    harmonic_zero_point_energy,
)


class HarmonicOscillatorReferenceTests(unittest.TestCase):
    def test_levels_and_diatomic_zero_point_agree(self):
        frequency = 1.0e13
        zero = harmonic_zero_point_energy(frequency)
        self.assertAlmostEqual(zero, 0.5 * H_PLANCK * frequency, delta=1e-30)
        self.assertAlmostEqual(
            harmonic_oscillator_energy(2, frequency),
            2.5 * H_PLANCK * frequency,
            delta=1e-30,
        )
        exam = diatomic_harmonic_vibrations()
        self.assertAlmostEqual(
            exam["zero_point_energy_ev"],
            harmonic_zero_point_energy(exam["frequency_hz"]) / E_CHARGE,
            places=12,
        )
        cold = harmonic_oscillator_thermal_energy(frequency, 1.0)
        self.assertAlmostEqual(cold, zero, delta=1e-30)
        hot = harmonic_oscillator_thermal_energy(1.0e10, 300.0)
        self.assertGreater(hot, harmonic_zero_point_energy(1.0e10))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            harmonic_oscillator_energy(-1, 1.0e13)
        with self.assertRaises(ValueError):
            harmonic_oscillator_energy(0, 0.0)
        with self.assertRaises(ValueError):
            harmonic_zero_point_energy(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
