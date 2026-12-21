"""Scientific acceptance of capillarity closed forms."""

import math, unittest

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.capillarity_reference import (
    capillary_rise,
    soap_bubble_pressure,
    surface_energy,
    young_laplace_sphere_pressure,
)


class CapillarityReferenceTests(unittest.TestCase):
    def test_laplace_and_jurin_identities(self):
        self.assertAlmostEqual(young_laplace_sphere_pressure(0.072, 0.001), 144.0, places=12)
        self.assertAlmostEqual(soap_bubble_pressure(0.072, 0.001), 288.0, places=12)
        rise = capillary_rise(0.072, 0.0, 1000.0, 0.001, STANDARD_GRAVITY_MPS2)
        expected = 2.0 * 0.072 / (1000.0 * STANDARD_GRAVITY_MPS2 * 0.001)
        self.assertAlmostEqual(rise, expected, places=12)
        self.assertAlmostEqual(surface_energy(0.072, 0.01), 0.00072, places=15)
        self.assertLess(capillary_rise(0.072, math.pi, 1000.0, 0.001), 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            young_laplace_sphere_pressure(0.07, 0.0)
        with self.assertRaises(ValueError):
            capillary_rise(0.07, math.pi + 0.1, 1000.0, 0.001)
        with self.assertRaises(ValueError):
            soap_bubble_pressure(-0.07, 0.001)


if __name__ == "__main__":
    unittest.main()
