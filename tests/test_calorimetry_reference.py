"""Scientific acceptance of calorimetry closed forms."""

import unittest

from ssislib.calorimetry_reference import (
    calorimetric_equilibrium_temperature,
    heat_capacity_energy,
    temperature_change_from_heat,
)


class CalorimetryReferenceTests(unittest.TestCase):
    def test_heat_and_equilibrium_hand_identity(self):
        self.assertAlmostEqual(heat_capacity_energy(2.0, 500.0, 10.0), 10000.0, places=12)
        self.assertAlmostEqual(temperature_change_from_heat(10000.0, 2.0, 500.0), 10.0, places=12)
        self.assertAlmostEqual(
            calorimetric_equilibrium_temperature(1.0, 100.0, 300.0, 1.0, 100.0, 400.0),
            350.0,
            places=12,
        )

    def test_mixture_heat_balance(self):
        equilibrium = calorimetric_equilibrium_temperature(2.0, 400.0, 280.0, 1.0, 800.0, 340.0)
        heat1 = heat_capacity_energy(2.0, 400.0, equilibrium - 280.0)
        heat2 = heat_capacity_energy(1.0, 800.0, equilibrium - 340.0)
        self.assertAlmostEqual(heat1 + heat2, 0.0, places=9)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            heat_capacity_energy(0.0, 100.0, 1.0)
        with self.assertRaises(ValueError):
            temperature_change_from_heat(1.0, 1.0, -1.0)
        with self.assertRaises(ValueError):
            calorimetric_equilibrium_temperature(1.0, 1.0, 0.0, 1.0, 1.0, 300.0)
        with self.assertRaises(ValueError):
            heat_capacity_energy(True, 1.0, 1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
