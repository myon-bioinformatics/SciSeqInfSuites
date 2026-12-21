"""Scientific acceptance of Einstein-solid energy closed forms."""

import unittest

from ssislib.einstein_solid_reference import einstein_solid_state
from ssislib.exam_science_catalog import solve_exam_reference
from ssislib.exam_science_common import R_GAS


class EinsteinSolidReferenceTests(unittest.TestCase):
    def test_high_temperature_approaches_dulong_petit_and_exam_agrees(self):
        hot = einstein_solid_state(1.0e6, einstein_temp_k=240.0, moles=1.0)
        self.assertAlmostEqual(hot["dulong_petit_fraction"], 1.0, places=6)
        self.assertGreater(hot["internal_energy_j"], 1.5 * R_GAS * 240.0)
        exam = solve_exam_reference("einstein_solid_heat_capacity")
        state = einstein_solid_state(300.0)
        self.assertEqual(exam["internal_energy_j"], state["internal_energy_j"])
        self.assertEqual(exam["heat_capacity_j_k"], state["heat_capacity_j_k"])
        cold = einstein_solid_state(0.1, einstein_temp_k=240.0)
        self.assertEqual(cold["heat_capacity_j_k"], 0.0)
        self.assertAlmostEqual(cold["internal_energy_j"], 1.5 * R_GAS * 240.0, places=9)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            einstein_solid_state(0.0)
        with self.assertRaises(ValueError):
            einstein_solid_state(300.0, einstein_temp_k=0.0)
        with self.assertRaises(ValueError):
            einstein_solid_state(300.0, moles=-1.0)


if __name__ == "__main__":
    unittest.main()
