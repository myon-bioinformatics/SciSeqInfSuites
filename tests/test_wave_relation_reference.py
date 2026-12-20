"""Scientific acceptance of the wave relation closed forms."""

import unittest

from ssislib.wave_relation_reference import wave_frequency, wave_speed, wave_wavelength


class WaveRelationReferenceTests(unittest.TestCase):
    def test_speed_frequency_wavelength_round_trip(self):
        self.assertAlmostEqual(wave_speed(440.0, 0.75), 330.0, places=12)
        self.assertAlmostEqual(wave_wavelength(330.0, 440.0), 0.75, places=15)
        self.assertAlmostEqual(wave_frequency(330.0, 0.75), 440.0, places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            wave_speed(0.0, 1.0)
        with self.assertRaises(ValueError):
            wave_wavelength(1.0, -2.0)
        with self.assertRaises(ValueError):
            wave_frequency(1.0, float("nan"))


if __name__ == "__main__":
    unittest.main()
