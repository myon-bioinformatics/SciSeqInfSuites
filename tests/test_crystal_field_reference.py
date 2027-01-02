"""Tests for ssislib.crystal_field_reference (stdlib unittest only)."""

from __future__ import annotations

import math
import unittest

from ssislib.crystal_field_reference import (
    cfse_d_electron,
    crystal_field_splitting,
    polyhedral_so3_reduction,
)


class CrystalFieldReferenceTests(unittest.TestCase):
    def test_crystal_field_splitting_barycenter_and_levels(self) -> None:
        for geom in ("octahedral", "tetrahedral"):
            for l_val in (0, 1, 2, 3):
                with self.subTest(geometry=geom, l=l_val):
                    res = crystal_field_splitting(geom, l=l_val, dq_ev=0.1)
                    self.assertEqual(res["schema"], "ssis-crystal-field-splitting/1")
                    self.assertEqual(res["total_degeneracy"], 2 * l_val + 1)
                    self.assertTrue(math.isclose(float(res["barycenter_ev"]), 0.0, abs_tol=1e-12))

        oct_d = crystal_field_splitting("octahedral", l=2, dq_ev=0.1)
        self.assertTrue(math.isclose(float(oct_d["delta_ev"]), 1.0, abs_tol=1e-12))
        self.assertEqual([lv["label"] for lv in oct_d["levels"]], ["t2g", "eg"])

        tet_d = crystal_field_splitting("tetrahedral", l=2, dq_ev=0.1)
        self.assertTrue(math.isclose(float(tet_d["delta_ev"]), 4.0 / 9.0, abs_tol=1e-12))

        sq_d = crystal_field_splitting("square_planar", l=2, dq_ev=0.1)
        self.assertEqual(sq_d["point_group"], "D4h")
        self.assertEqual(sq_d["total_degeneracy"], 5)
        self.assertTrue(math.isclose(float(sq_d["barycenter_ev"]), 0.0, abs_tol=1e-12))

    def test_cfse_d_electron_textbook_values(self) -> None:
        cases = (
            ("octahedral", 3, "high", -12.0, 3),
            ("octahedral", 5, "high", 0.0, 5),
            ("octahedral", 6, "high", -4.0, 4),
            ("octahedral", 6, "low", -24.0, 0),
            ("octahedral", 8, "high", -12.0, 2),
            ("octahedral", 10, "high", 0.0, 0),
            ("tetrahedral", 2, "high", -16.0 / 3.0, 2),
            ("tetrahedral", 7, "high", -16.0 / 3.0, 3),
        )
        for geom, d_n, spin, exp_dq, exp_unpaired in cases:
            with self.subTest(geometry=geom, d=d_n, spin=spin):
                res = cfse_d_electron(geom, d_n, spin=spin, dq_ev=0.1)
                self.assertEqual(res["schema"], "ssis-cfse-d-electron/1")
                self.assertTrue(math.isclose(float(res["cfse_dq"]), exp_dq, abs_tol=1e-12))
                self.assertEqual(res["unpaired_electrons"], exp_unpaired)

    def test_polyhedral_so3_reductions(self) -> None:
        for grp in ("T", "O", "I"):
            for l_val in range(7):
                with self.subTest(group=grp, l=l_val):
                    res = polyhedral_so3_reduction(grp, l_val)
                    self.assertEqual(res["schema"], "ssis-so3-reduction/1")
                    self.assertEqual(res["dimension"], 2 * l_val + 1)

        self.assertEqual(polyhedral_so3_reduction("O", 2)["irreps"], {"E": 1, "T2": 1})
        self.assertEqual(polyhedral_so3_reduction("I", 2)["irreps"], {"H": 1})

    def test_negative_inputs(self) -> None:
        with self.assertRaises(ValueError):
            crystal_field_splitting("cubic")
        with self.assertRaises(ValueError):
            crystal_field_splitting("square_planar", l=3)
        with self.assertRaises(ValueError):
            crystal_field_splitting("octahedral", dq_ev=-0.1)
        with self.assertRaises(ValueError):
            cfse_d_electron("octahedral", 11)
        with self.assertRaises(ValueError):
            cfse_d_electron("octahedral", 5, spin="medium")
        with self.assertRaises(ValueError):
            polyhedral_so3_reduction("D4", 2)
        with self.assertRaises(ValueError):
            polyhedral_so3_reduction("O", 7)


if __name__ == "__main__":
    unittest.main()
