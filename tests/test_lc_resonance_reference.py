"""Scientific acceptance of ideal LC resonance closed forms."""

import math
import unittest

from ssislib.lc_resonance_reference import lc_angular_frequency, lc_frequency


class LcResonanceReferenceTests(unittest.TestCase):
    def test_frequency_matches_angular_frequency(self):
        omega = lc_angular_frequency(0.5, 2.0)
        self.assertAlmostEqual(omega, 1.0, places=15)
        self.assertAlmostEqual(lc_frequency(0.5, 2.0), omega / (2.0 * math.pi), places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            lc_angular_frequency(0.0, 1.0)
        with self.assertRaises(ValueError):
            lc_frequency(1.0, -1.0)


if __name__ == "__main__":
    unittest.main()
