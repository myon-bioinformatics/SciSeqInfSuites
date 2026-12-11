"""Tests for ssislib.vacuum_fill_reference."""

import math
import unittest

from ssislib.vacuum_fill_reference import adiabatic_vacuum_fill


class VacuumFillReferenceTests(unittest.TestCase):
    def test_diatomic_air_27c_heats_to_1_4x_kelvin(self) -> None:
        res = adiabatic_vacuum_fill(300.0, gamma=1.4)
        self.assertAlmostEqual(res["temp_final_k"], 420.0, places=12)
        self.assertAlmostEqual(res["temp_final_c"], 420.0 - 273.15, places=12)

    def test_monatomic_gas_heats_to_5_3_kelvin(self) -> None:
        res = adiabatic_vacuum_fill(300.0, gamma=5.0 / 3.0)
        self.assertAlmostEqual(res["temp_final_k"], 500.0, places=12)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            adiabatic_vacuum_fill(0.0)
        with self.assertRaises(ValueError):
            adiabatic_vacuum_fill(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            adiabatic_vacuum_fill(300.0, gamma=1.0)
        with self.assertRaises(ValueError):
            adiabatic_vacuum_fill(math.nan)


if __name__ == "__main__":
    unittest.main()
