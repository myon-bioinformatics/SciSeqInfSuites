"""Scientific acceptance of Bohr hydrogen closed forms."""

import unittest

from ssislib.bohr_hydrogen_reference import bohr_level_energy_ev, bohr_transition
from ssislib.exam_science_catalog import bohr_hydrogen_transition
from ssislib.exam_science_common import RYDBERG_EV


class BohrHydrogenReferenceTests(unittest.TestCase):
    def test_transition_matches_level_difference_and_exam(self):
        self.assertAlmostEqual(bohr_level_energy_ev(1), -RYDBERG_EV, places=12)
        state = bohr_transition(3, 2)
        expected = RYDBERG_EV * abs(1.0 / 4.0 - 1.0 / 9.0)
        self.assertAlmostEqual(state["photon_energy_ev"], expected, places=12)
        exam = bohr_hydrogen_transition(n_initial=3, n_final=2)
        self.assertEqual(exam["photon_energy_ev"], state["photon_energy_ev"])
        self.assertEqual(exam["wavelength_m"], state["wavelength_m"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            bohr_level_energy_ev(0)
        with self.assertRaises(ValueError):
            bohr_transition(2, 2)
        with self.assertRaises(ValueError):
            bohr_transition(True, 2)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
