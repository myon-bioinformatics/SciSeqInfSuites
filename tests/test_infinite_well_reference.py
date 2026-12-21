"""Scientific acceptance of infinite-well energy closed forms."""

import unittest

from ssislib.exam_science_catalog import infinite_well_quantum
from ssislib.exam_science_common import H_PLANCK, M_ELECTRON
from ssislib.infinite_well_reference import infinite_well_energy


class InfiniteWellReferenceTests(unittest.TestCase):
    def test_ground_state_and_exam_agree(self):
        length = 1.0e-9
        energy = infinite_well_energy(1, length, M_ELECTRON)
        expected = (H_PLANCK * H_PLANCK) / (8.0 * M_ELECTRON * length * length)
        self.assertAlmostEqual(energy, expected, delta=1e-30)
        self.assertAlmostEqual(infinite_well_energy(2, length, M_ELECTRON), 4.0 * energy, delta=1e-30)
        exam = infinite_well_quantum(quantum_n=2, well_length_m=length, mass_kg=M_ELECTRON)
        self.assertEqual(exam["energy_j"], infinite_well_energy(2, length, M_ELECTRON))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            infinite_well_energy(0, 1.0e-9, M_ELECTRON)
        with self.assertRaises(ValueError):
            infinite_well_energy(1, 0.0, M_ELECTRON)
        with self.assertRaises(ValueError):
            infinite_well_energy(True, 1.0e-9, M_ELECTRON)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
