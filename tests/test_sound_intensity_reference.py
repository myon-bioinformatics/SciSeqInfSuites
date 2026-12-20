"""Scientific acceptance of sound intensity closed forms."""

import math
import unittest

from ssislib.sound_intensity_reference import (
    REFERENCE_INTENSITY_W_M2,
    sound_intensity_level,
    spherical_sound_intensity,
)


class SoundIntensityReferenceTests(unittest.TestCase):
    def test_inverse_square_and_reference_level(self):
        near = spherical_sound_intensity(4.0 * math.pi, 1.0)
        far = spherical_sound_intensity(4.0 * math.pi, 2.0)
        self.assertAlmostEqual(near, 1.0, places=15)
        self.assertAlmostEqual(far, 0.25, places=15)
        self.assertAlmostEqual(sound_intensity_level(REFERENCE_INTENSITY_W_M2), 0.0, places=15)
        self.assertAlmostEqual(sound_intensity_level(1.0e-10), 20.0, places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            spherical_sound_intensity(1.0, 0.0)
        with self.assertRaises(ValueError):
            sound_intensity_level(0.0)
        with self.assertRaises(ValueError):
            sound_intensity_level(1.0e-6, -1.0)


if __name__ == "__main__":
    unittest.main()
