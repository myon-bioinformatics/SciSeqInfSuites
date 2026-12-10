import math
import unittest

from ssislib import daniell_cell_reference as ref
from ssislib.electrochemistry import FARADAY_C_PER_MOL


class DaniellCellReferenceTests(unittest.TestCase):
    def test_standard_nernst_and_concentration_shift(self):
        self.assertAlmostEqual(ref.nernst_emf(1.0, 1.0, 25.0), ref.E0_CELL_V, places=12)
        self.assertGreater(ref.nernst_emf(0.1, 1.0, 25.0), ref.E0_CELL_V)
        self.assertLess(ref.nernst_emf(1.0, 0.1, 25.0), ref.E0_CELL_V)

    def test_faraday_stoichiometry_conserves_charge(self):
        out = ref.faraday_stoichiometry(2.0, FARADAY_C_PER_MOL)
        self.assertAlmostEqual(out["electrons_mol"], 2.0, places=9)
        self.assertAlmostEqual(out["zn_dissolved_mol"], 1.0, places=9)
        self.assertAlmostEqual(out["cu_deposited_mol"], 1.0, places=9)

    def test_charge_and_limiting_reagent(self):
        for zn, cu, extent in ((0., 2., 0.), (2., 0., 0.), (1., 2., 1.), (2., 1., 1.), (2., 2., 2.)):
            with self.subTest(zn=zn, cu=cu):
                capacity = ref.reaction_capacity(zn, cu)
                self.assertEqual(capacity["reaction_mol"], extent)
                charge = capacity["charge_c"]
                self.assertAlmostEqual(charge, 2 * FARADAY_C_PER_MOL * extent)
                self.assertAlmostEqual(ref.faraday_from_charge(charge)["zn_dissolved_mol"], extent)
                self.assertEqual(ref.faraday_from_charge(charge), ref.faraday_stoichiometry(charge, 1.0))
        for bad in (-1., math.nan, math.inf, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ref.faraday_from_charge(bad)
                with self.assertRaises(ValueError):
                    ref.reaction_capacity(bad, 1.)
                with self.assertRaises(ValueError):
                    ref.reaction_capacity(1., bad)
        with self.assertRaises(ValueError):
            ref.faraday_stoichiometry(1e308, 1e308)
        with self.assertRaises(ValueError):
            ref.reaction_capacity(1e308, 1e308)

    def test_nernst_extreme_ratio_does_not_overflow_or_underflow(self):
        self.assertTrue(math.isfinite(ref.nernst_emf(1e-300, 1e300)))
        self.assertTrue(math.isfinite(ref.nernst_emf(1e300, 1e-300)))
        self.assertAlmostEqual(ref.nernst_emf(1e-300, 1e300) +
                               ref.nernst_emf(1e300, 1e-300), 2 * ref.E0_CELL_V)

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
