"""Scientific acceptance of the Cockcroft-Walton closed forms."""
import unittest

from ssislib.cockcroft_walton_reference import (
    cockcroft_walton_facts,
    diode_conducts,
    ladder_capacitor_voltage,
    ladder_potential,
    part1_battery_work,
    part1_states,
    settled_capacitor_energy,
)
from ssislib.parallel_plate_capacitor_reference import capacitor_energy_from_voltage


class CockcroftWaltonReferenceTests(unittest.TestCase):
    def test_part1_states_energy_and_battery_work(self):
        states = part1_states(1.0)
        self.assertEqual(states["immediate_positive_v1"], 0.0)
        self.assertEqual(states["immediate_positive_v2"], 1.0)
        self.assertEqual(states["settled_positive_v1"], 1.0)
        self.assertEqual(states["settled_positive_v2"], 1.0)
        self.assertEqual(states["immediate_negative_v1"], 1.0)
        self.assertEqual(states["immediate_negative_v2"], -1.0)
        self.assertEqual(states["settled_negative_v1"], 0.0)
        self.assertEqual(states["settled_negative_v2"], 0.0)
        self.assertEqual(settled_capacitor_energy(2.0, 3.0), capacitor_energy_from_voltage(2.0, 3.0))
        self.assertEqual(part1_battery_work(2.0, 3.0), 36.0)

    def test_settled_ladder_matches_the_exam_potentials(self):
        for stages in (1, 2, 4):
            self.assertEqual(ladder_potential(2 * stages - 1, stages, 1.0), float(2 * stages - 1))
            self.assertEqual(ladder_potential(2 * stages, stages, 1.0), float(2 * stages + 1))
            self.assertEqual(ladder_capacitor_voltage(1, 1.0), 1.0)
            self.assertEqual(ladder_capacitor_voltage(2, 1.0), 2.0)
        self.assertTrue(diode_conducts(1.0, 1.0))
        self.assertFalse(diode_conducts(0.0, 1.0))

    def test_facts_do_not_claim_a_frame_printed_two_volts(self):
        facts = cockcroft_walton_facts()
        self.assertEqual(facts["printed_source_v"], 1.0)
        self.assertFalse(facts["frame_printed_two_volt"])
        self.assertTrue(facts["preview_capacitor_marked_unknown"])

    def test_rejects_bad_stage_and_node(self):
        with self.assertRaises(ValueError):
            ladder_potential(1, 0, 1.0)
        with self.assertRaises(ValueError):
            ladder_potential(5, 2, 1.0)
        with self.assertRaises(ValueError):
            ladder_capacitor_voltage(0, 1.0)


if __name__ == "__main__":
    unittest.main()
