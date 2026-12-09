import math
import unittest

from ssislib import daniell_cell_reference as ref


class DaniellCellReferenceTests(unittest.TestCase):
    def test_standard_nernst_and_concentration_shift(self):
        self.assertAlmostEqual(ref.nernst_emf(1.0, 1.0, 25.0), ref.E0_CELL_V, places=12)
        self.assertGreater(ref.nernst_emf(0.1, 1.0, 25.0), ref.E0_CELL_V)
        self.assertLess(ref.nernst_emf(1.0, 0.1, 25.0), ref.E0_CELL_V)

    def test_faraday_stoichiometry_conserves_charge(self):
        out = ref.faraday_stoichiometry(2.0, 96485.33212)
        self.assertAlmostEqual(out["electrons_mol"], 2.0, places=9)
        self.assertAlmostEqual(out["zn_dissolved_mol"], 1.0, places=9)
        self.assertAlmostEqual(out["cu_deposited_mol"], 1.0, places=9)

    def test_partition_regimes_and_validation(self):
        self.assertFalse(ref.partition_regime("none")["sustained_external_current"])
        self.assertFalse(ref.partition_regime("impermeable")["sustained_external_current"])
        self.assertTrue(ref.partition_regime("porous")["sustained_external_current"])
        for bad in (0.0, -1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                ref.nernst_emf(bad, 1.0)
        with self.assertRaises(ValueError):
            ref.nernst_emf(1.0, 1.0, temp_c=-273.15)
        with self.assertRaises(ValueError):
            ref.partition_regime("salt-bridge-only")


if __name__ == "__main__":
    unittest.main()
