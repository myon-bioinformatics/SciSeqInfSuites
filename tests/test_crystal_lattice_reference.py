"""Unit tests for ssislib.crystal_lattice_reference."""

from __future__ import annotations

import math
import unittest

from ssislib.crystal_lattice_reference import (
    bloch_ring_spectrum,
    crystallographic_restriction_check,
    lattice_2d_dispersion,
)


class CrystalLatticeReferenceTests(unittest.TestCase):
    def test_crystallographic_restriction_allows_only_1_2_3_4_6(self) -> None:
        allowed = [n for n in range(1, 13) if crystallographic_restriction_check(n)["allowed"]]
        self.assertEqual(allowed, [1, 2, 3, 4, 6])
        self.assertEqual(crystallographic_restriction_check(4)["lattice_family"], "square_gaussian")
        self.assertEqual(crystallographic_restriction_check(3)["lattice_family"], "hexagonal_eisenstein")
        self.assertEqual(crystallographic_restriction_check(6)["lattice_family"], "hexagonal_eisenstein")
        self.assertEqual(crystallographic_restriction_check(5)["lattice_family"], "forbidden_quasicrystal")
        self.assertEqual(crystallographic_restriction_check(8)["lattice_family"], "forbidden_quasicrystal")

    def test_bloch_ring_spectra_benzene_and_square(self) -> None:
        benzene = bloch_ring_spectrum(6, on_site_ev=0.0, hopping_ev=-1.0)
        expected_c6 = [-2.0, -1.0, -1.0, 1.0, 1.0, 2.0]
        for got, exp in zip(benzene["sorted_levels_ev"], expected_c6, strict=True):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertAlmostEqual(benzene["trace_ev"], 0.0, places=12)
        self.assertAlmostEqual(benzene["bandwidth_ev"], 4.0, places=12)

        square = bloch_ring_spectrum(4, on_site_ev=0.0, hopping_ev=-1.0)
        for got, exp in zip(square["sorted_levels_ev"], [-2.0, 0.0, 0.0, 2.0], strict=True):
            self.assertAlmostEqual(got, exp, places=12)

    def test_2d_dispersion_symmetries_and_dirac_point(self) -> None:
        kx, ky = 0.7, -1.1
        # Square C4: 90° rotation invariance
        e0 = lattice_2d_dispersion(kx, ky, lattice="square")["energy_ev"]
        e90 = lattice_2d_dispersion(-ky, kx, lattice="square")["energy_ev"]
        self.assertAlmostEqual(e0, e90, places=12)

        # Triangular C6: 60° rotation invariance
        c60, s60 = 0.5, math.sqrt(3.0) * 0.5
        t0 = lattice_2d_dispersion(kx, ky, lattice="triangular")["energy_ev"]
        t60 = lattice_2d_dispersion(c60 * kx - s60 * ky, s60 * kx + c60 * ky, lattice="triangular")["energy_ev"]
        self.assertAlmostEqual(t0, t60, places=12)

        # Honeycomb Dirac point K = (4π / (3√3), 0)
        dirac = lattice_2d_dispersion(4.0 * math.pi / (3.0 * math.sqrt(3.0)), 0.0, lattice="honeycomb")
        self.assertAlmostEqual(dirac["structure_factor_abs"], 0.0, places=12)
        self.assertAlmostEqual(dirac["band_gap_ev"], 0.0, places=12)

    def test_small_nonzero_energies_are_not_clipped(self) -> None:
        for alpha in (1e-20, -1e-20):
            result = bloch_ring_spectrum(4, on_site_ev=alpha, hopping_ev=0.0)
            self.assertEqual(result["levels_by_k"], [alpha] * 4)
            self.assertEqual(result["trace_ev"], 4 * alpha)
            result = bloch_ring_spectrum(4, on_site_ev=alpha, hopping_ev=1e-20)
            self.assertEqual(result["levels_by_k"][1::2], [alpha, alpha])
        for lattice, factor in (("square", 4), ("triangular", 6)):
            for hopping in (1e-20, -1e-20):
                result = lattice_2d_dispersion(0.0, 0.0, lattice=lattice, hopping_ev=hopping)
                self.assertAlmostEqual(result["energy_ev"] / hopping, factor, places=12)
        self.assertEqual(bloch_ring_spectrum(1, on_site_ev=1.0, hopping_ev=-0.5)["trace_ev"], 0.0)

    def test_honeycomb_resolves_small_nonzero_dirac_gap(self) -> None:
        K = 4.0 * math.pi / (3.0 * math.sqrt(3.0))
        for delta in (1e-12, -1e-12, 1e-9, -1e-9, 1e-7):
            kx = K + delta
            expected = abs(1.0 + 2.0 * math.cos(0.5 * math.sqrt(3.0) * kx))
            result = lattice_2d_dispersion(kx, 0.0, lattice="honeycomb")
            self.assertGreater(result["band_gap_ev"], 0.0)
            self.assertAlmostEqual(result["band_gap_ev"] / (2.0 * expected), 1.0, places=12)
        # Check the independent sine component as well as the real one.
        result = lattice_2d_dispersion(K, 1e-9, lattice="honeycomb")
        self.assertAlmostEqual(result["band_gap_ev"] / 3e-9, 1.0, places=6)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            crystallographic_restriction_check(0)
        with self.assertRaises(ValueError):
            crystallographic_restriction_check(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bloch_ring_spectrum(0)
        with self.assertRaises(ValueError):
            lattice_2d_dispersion(0.0, 0.0, lattice="kagome")
        with self.assertRaises(ValueError):
            lattice_2d_dispersion(math.nan, 0.0)


if __name__ == "__main__":
    unittest.main()
