"""Scientific acceptance of parallel-plate capacitor closed forms."""

import unittest

from ssislib.maxwell_vacuum_reference import EPSILON_0
from ssislib.parallel_plate_capacitor_reference import (
    capacitor_charge,
    capacitor_energy_from_charge,
    capacitor_energy_from_voltage,
    parallel_capacitance,
    parallel_plate_capacitance,
    series_capacitance,
)


class ParallelPlateCapacitorReferenceTests(unittest.TestCase):
    def test_capacitance_hand_identity(self):
        area, gap = 0.02, 0.001
        vacuum = parallel_plate_capacitance(area, gap)
        self.assertAlmostEqual(vacuum, EPSILON_0 * area / gap, places=20)
        dielectric = parallel_plate_capacitance(area, gap, 4.0)
        self.assertAlmostEqual(dielectric, 4.0 * vacuum, places=20)

    def test_charge_sign_follows_voltage_and_energy_is_nonnegative(self):
        capacitance = 2.0e-6
        self.assertGreater(capacitor_charge(capacitance, 5.0), 0.0)
        self.assertLess(capacitor_charge(capacitance, -5.0), 0.0)
        self.assertAlmostEqual(capacitor_energy_from_voltage(capacitance, 5.0), 2.5e-5, places=15)
        self.assertAlmostEqual(
            capacitor_energy_from_voltage(capacitance, -5.0),
            capacitor_energy_from_voltage(capacitance, 5.0),
            places=15,
        )

    def test_energy_forms_and_series_parallel_identities(self):
        capacitance = parallel_plate_capacitance(0.01, 0.002, 2.5)
        voltage = 12.0
        charge = capacitor_charge(capacitance, voltage)
        energy_v = capacitor_energy_from_voltage(capacitance, voltage)
        energy_q = capacitor_energy_from_charge(charge, capacitance)
        self.assertAlmostEqual(energy_v, energy_q, places=18)
        self.assertAlmostEqual(energy_v, 0.5 * charge * voltage, places=18)
        series = series_capacitance((2.0e-6, 2.0e-6))
        parallel = parallel_capacitance((2.0e-6, 3.0e-6))
        self.assertAlmostEqual(series, 1.0e-6, places=18)
        self.assertAlmostEqual(parallel, 5.0e-6, places=18)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            parallel_plate_capacitance(0.01, 0.0)
        with self.assertRaises(ValueError):
            parallel_plate_capacitance(0.01, 0.001, 0.5)
        with self.assertRaises(ValueError):
            capacitor_charge(0.0, 1.0)
        with self.assertRaises(ValueError):
            capacitor_energy_from_charge(1.0e-6, -1.0e-6)
        with self.assertRaises(ValueError):
            series_capacitance(())
        with self.assertRaises(ValueError):
            parallel_capacitance((1.0e-6, 0.0))
        with self.assertRaises(ValueError):
            parallel_plate_capacitance(True, 0.001)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
