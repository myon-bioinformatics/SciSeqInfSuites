"""Scientific acceptance of incompressible hydrostatic-pressure closed forms."""

import unittest

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.hydrostatic_pressure_reference import hydrostatic_pressure


class HydrostaticPressureReferenceTests(unittest.TestCase):
    def test_pressure_hand_identity(self):
        pressure = hydrostatic_pressure(101325.0, 1000.0, 10.0)
        expected = 101325.0 + 1000.0 * STANDARD_GRAVITY_MPS2 * 10.0
        self.assertAlmostEqual(pressure, expected, places=8)

    def test_pressure_increases_with_depth(self):
        surface = hydrostatic_pressure(1.0e5, 800.0, 0.0)
        deep = hydrostatic_pressure(1.0e5, 800.0, 5.0)
        self.assertAlmostEqual(surface, 1.0e5, places=8)
        self.assertGreater(deep, surface)

    def test_pressure_difference_equals_rho_g_h(self):
        p0, density, depth, gravity = 2.0e5, 1025.0, 12.0, 9.81
        pressure = hydrostatic_pressure(p0, density, depth, gravity)
        self.assertAlmostEqual(pressure - p0, density * gravity * depth, places=8)
        default_g = hydrostatic_pressure(p0, density, depth)
        self.assertAlmostEqual(
            default_g,
            hydrostatic_pressure(p0, density, depth, STANDARD_GRAVITY_MPS2),
            places=12,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            hydrostatic_pressure(1.0e5, 0.0, 1.0)
        with self.assertRaises(ValueError):
            hydrostatic_pressure(1.0e5, 1000.0, -0.1)
        with self.assertRaises(ValueError):
            hydrostatic_pressure(1.0e5, 1000.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            hydrostatic_pressure(float("nan"), 1000.0, 1.0)
        with self.assertRaises(ValueError):
            hydrostatic_pressure(1.0e5, True, 1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
