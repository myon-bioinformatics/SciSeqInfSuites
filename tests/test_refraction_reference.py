"""Scientific acceptance of Snell refraction closed forms."""

import math
import unittest

from ssislib.refraction_reference import (
    critical_angle,
    is_total_internal_reflection,
    snell_refracted_angle,
)


class RefractionReferenceTests(unittest.TestCase):
    def test_snell_and_critical_angle(self):
        refracted = snell_refracted_angle(1.0, math.radians(30.0), 1.5)
        self.assertAlmostEqual(math.sin(refracted), math.sin(math.radians(30.0)) / 1.5, places=15)
        angle = critical_angle(1.5, 1.0)
        self.assertAlmostEqual(math.sin(angle), 1.0 / 1.5, places=15)
        self.assertFalse(is_total_internal_reflection(1.5, angle, 1.0))
        self.assertTrue(is_total_internal_reflection(1.5, angle + 0.01, 1.0))
        self.assertAlmostEqual(snell_refracted_angle(1.5, angle, 1.0), 0.5 * math.pi, places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            snell_refracted_angle(1.5, 1.2, 1.0)
        with self.assertRaises(ValueError):
            critical_angle(1.0, 1.5)
        with self.assertRaises(ValueError):
            snell_refracted_angle(1.0, 0.5 * math.pi, 1.5)
        with self.assertRaises(ValueError):
            is_total_internal_reflection(1.0, -0.1, 1.5)


if __name__ == "__main__":
    unittest.main()
