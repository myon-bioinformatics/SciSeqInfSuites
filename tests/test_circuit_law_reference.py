"""Scientific acceptance of closed-form circuit laws and residuals."""

import unittest

from ssislib.circuit_law_reference import (
    electric_energy,
    electric_power,
    electric_power_from_current,
    electric_power_from_voltage,
    joule_heat_energy,
    joule_heat_from_voltage,
    kcl_residual,
    kvl_residual,
    ohm_current,
    ohm_resistance,
    ohm_voltage,
    parallel_resistance,
    series_resistance,
)


class CircuitLawReferenceTests(unittest.TestCase):
    def test_ohm_hand_identity_and_inverses(self):
        self.assertAlmostEqual(ohm_voltage(0.25, 8.0), 2.0, places=15)
        self.assertAlmostEqual(ohm_current(2.0, 8.0), 0.25, places=15)
        self.assertAlmostEqual(ohm_resistance(2.0, 0.25), 8.0, places=15)
        self.assertAlmostEqual(ohm_voltage(-0.5, 10.0), -5.0, places=15)

    def test_passive_sign_convention(self):
        self.assertGreater(ohm_voltage(1.0, 4.0), 0.0)
        self.assertLess(ohm_voltage(-1.0, 4.0), 0.0)
        self.assertAlmostEqual(ohm_current(-6.0, 3.0), -2.0, places=15)

    def test_series_parallel_and_ohm_cross_identity(self):
        series = series_resistance((2.0, 3.0, 5.0))
        parallel = parallel_resistance((2.0, 2.0))
        self.assertAlmostEqual(series, 10.0, places=15)
        self.assertAlmostEqual(parallel, 1.0, places=15)
        current = ohm_current(10.0, series)
        self.assertAlmostEqual(ohm_voltage(current, series), 10.0, places=15)
        self.assertAlmostEqual(
            parallel_resistance((4.0, 4.0, 4.0)),
            4.0 / 3.0,
            places=15,
        )

    def test_kcl_kvl_residuals_and_sign_convention(self):
        self.assertAlmostEqual(kcl_residual((2.0, -0.5, -1.5)), 0.0, places=15)
        self.assertAlmostEqual(kcl_residual((1.0, -0.25)), 0.75, places=15)
        self.assertAlmostEqual(kvl_residual((12.0, -4.0, -8.0)), 0.0, places=15)
        self.assertGreater(kvl_residual((5.0, -1.0)), 0.0)
        voltage = ohm_voltage(2.0, 3.0)
        self.assertAlmostEqual(kvl_residual((6.0, -voltage)), 0.0, places=15)

    def test_electric_power_matches_ohm(self):
        self.assertAlmostEqual(electric_power(2.0, 0.25), 0.5, places=15)
        self.assertAlmostEqual(electric_power_from_current(0.25, 8.0), 0.5, places=15)
        self.assertAlmostEqual(electric_power_from_voltage(2.0, 8.0), 0.5, places=15)
        self.assertAlmostEqual(electric_energy(2.0, 0.25, 4.0), 2.0, places=15)
        self.assertAlmostEqual(joule_heat_energy(0.25, 8.0, 4.0), 2.0, places=15)
        self.assertAlmostEqual(joule_heat_from_voltage(2.0, 8.0, 4.0), 2.0, places=15)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            ohm_voltage(1.0, 0.0)
        with self.assertRaises(ValueError):
            ohm_current(1.0, -2.0)
        with self.assertRaises(ValueError):
            ohm_resistance(1.0, 0.0)
        with self.assertRaises(ValueError):
            ohm_resistance(1.0, -1.0)
        with self.assertRaises(ValueError):
            ohm_voltage(True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            series_resistance(())
        with self.assertRaises(ValueError):
            series_resistance((1.0, 0.0))
        with self.assertRaises(ValueError):
            parallel_resistance((2.0, float("nan")))
        with self.assertRaises(ValueError):
            kcl_residual([])
        with self.assertRaises(ValueError):
            kvl_residual((1.0, float("inf")))
        with self.assertRaises(ValueError):
            electric_power_from_current(1.0, 0.0)
        with self.assertRaises(ValueError):
            electric_power_from_voltage(1.0, -2.0)
        with self.assertRaises(ValueError):
            joule_heat_energy(1.0, 2.0, -1.0)
        with self.assertRaises(ValueError):
            electric_energy(1.0, 1.0, float("nan"))


if __name__ == "__main__":
    unittest.main()
