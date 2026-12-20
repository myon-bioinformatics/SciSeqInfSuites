"""Scientific acceptance of Fourier conduction closed forms."""

import unittest

from ssislib.thermal_conduction_reference import (
    conduction_heat_current,
    plane_wall_thermal_resistance,
)


class ThermalConductionReferenceTests(unittest.TestCase):
    def test_heat_current_matches_resistance(self):
        resistance = plane_wall_thermal_resistance(2.0, 0.5, 0.1)
        self.assertAlmostEqual(resistance, 0.1, places=15)
        current = conduction_heat_current(2.0, 0.5, 0.1, 310.0, 300.0)
        self.assertAlmostEqual(current, 10.0 / resistance, places=12)
        self.assertAlmostEqual(current, 100.0, places=12)

    def test_reversed_temperatures_flip_the_current(self):
        forward = conduction_heat_current(1.0, 1.0, 1.0, 320.0, 300.0)
        reverse = conduction_heat_current(1.0, 1.0, 1.0, 300.0, 320.0)
        self.assertAlmostEqual(forward, -reverse, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            plane_wall_thermal_resistance(0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            conduction_heat_current(1.0, 1.0, 0.0, 300.0, 290.0)
        with self.assertRaises(ValueError):
            conduction_heat_current(1.0, 1.0, 1.0, -1.0, 290.0)


if __name__ == "__main__":
    unittest.main()
