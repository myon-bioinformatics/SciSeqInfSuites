"""Tests for ssislib.point_group_vibrations_reference (stdlib unittest only)."""

from __future__ import annotations

import math
import unittest

from ssislib.point_group_vibrations_reference import (
    bravais_2d_dispersion,
    molecular_normal_modes_reference,
)


class PointGroupVibrationsReferenceTests(unittest.TestCase):
    def test_molecular_normal_modes_reference(self) -> None:
        expected = (
            ("H2O", "C2v", 3, 3, 3, 0, False),
            ("NH3", "C3v", 6, 6, 6, 0, False),
            ("XeF4", "D4h", 9, 5, 3, 1, True),
            ("C6H6", "D6h", 30, 7, 12, 11, True),
        )
        for mol, pg, modes, ir_n, raman_n, silent_n, excl in expected:
            with self.subTest(molecule=mol):
                res = molecular_normal_modes_reference(mol)
                self.assertEqual(res["schema"], "ssis-molecular-vibrations/1")
                self.assertEqual(res["point_group"], pg)
                self.assertEqual(res["vibrational_modes"], modes)
                self.assertEqual(res["ir_active_modes"], ir_n)
                self.assertEqual(res["raman_active_modes"], raman_n)
                self.assertEqual(res["silent_modes"], silent_n)
                self.assertIs(res["mutual_exclusion_holds"], excl)

    def test_bravais_2d_dispersion_high_symmetry_and_velocity(self) -> None:
        sq_g = bravais_2d_dispersion("square", 0.0, 0.0, hopping_ev=-1.0)
        sq_m = bravais_2d_dispersion("square", math.pi, math.pi, hopping_ev=-1.0)
        self.assertEqual(sq_g["ring_family"], "gaussian")
        self.assertEqual(sq_g["point_group"], "D4")
        self.assertTrue(math.isclose(float(sq_g["energy_ev"]), -4.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(float(sq_m["energy_ev"]), 4.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(float(sq_g["bandwidth_ev"]), 8.0, abs_tol=1e-12))

        tri_g = bravais_2d_dispersion("triangular", 0.0, 0.0, hopping_ev=-1.0)
        tri_k = bravais_2d_dispersion("triangular", 4.0 * math.pi / 3.0, 0.0, hopping_ev=-1.0)
        self.assertEqual(tri_g["ring_family"], "eisenstein")
        self.assertEqual(tri_g["point_group"], "D6")
        self.assertTrue(math.isclose(float(tri_g["energy_ev"]), -6.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(float(tri_k["energy_ev"]), 3.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(float(tri_g["bandwidth_ev"]), 9.0, abs_tol=1e-12))

        hon_g = bravais_2d_dispersion("honeycomb", 0.0, 0.0, hopping_ev=-1.0)
        hon_k = bravais_2d_dispersion("honeycomb", 4.0 * math.pi / 3.0, 0.0, hopping_ev=-1.0)
        self.assertEqual(hon_g["bands_ev"], (-3.0, 3.0))
        self.assertTrue(math.isclose(float(hon_g["bandwidth_ev"]), 6.0, abs_tol=1e-12))
        self.assertLess(float(hon_k["dirac_gap_ev"]), 1e-12)
        self.assertEqual(hon_k["group_velocity"], (0.0, 0.0))

        eps = 1e-6
        kx, ky = 0.7, -0.4
        for lattice in ("square", "triangular", "honeycomb"):
            with self.subTest(velocity_check=lattice):
                base = bravais_2d_dispersion(lattice, kx, ky, hopping_ev=-1.2)
                vx, vy = base["group_velocity"]  # type: ignore[misc]
                num_vx = (
                    float(bravais_2d_dispersion(lattice, kx + eps, ky, hopping_ev=-1.2)["energy_ev"])
                    - float(bravais_2d_dispersion(lattice, kx - eps, ky, hopping_ev=-1.2)["energy_ev"])
                ) / (2.0 * eps)
                num_vy = (
                    float(bravais_2d_dispersion(lattice, kx, ky + eps, hopping_ev=-1.2)["energy_ev"])
                    - float(bravais_2d_dispersion(lattice, kx, ky - eps, hopping_ev=-1.2)["energy_ev"])
                ) / (2.0 * eps)
                self.assertAlmostEqual(vx, num_vx, places=7)
                self.assertAlmostEqual(vy, num_vy, places=7)

    def test_negative_inputs(self) -> None:
        with self.assertRaises(ValueError):
            molecular_normal_modes_reference("UNKNOWN")
        with self.assertRaises(ValueError):
            bravais_2d_dispersion("cubic", 0.0, 0.0)
        with self.assertRaises(ValueError):
            bravais_2d_dispersion("square", float("nan"), 0.0)
        with self.assertRaises(ValueError):
            bravais_2d_dispersion("square", 0.0, 0.0, hopping_ev=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
