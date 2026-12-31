"""Unit tests for ssislib.crystal_lattice_reference."""

from __future__ import annotations

import math
import unittest

from ssislib.crystal_lattice_reference import (
    bloch_ring_spectrum,
    crystallographic_restriction_check,
    lattice_2d_dispersion,
    mass_spring_ring_spectrum,
    mass_spring_ring_mode_state,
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

    def test_mass_spring_ring_spectrum_and_cyclic_matrix(self) -> None:
        for n in (3, 4, 5, 6, 7, 8, 31, 256):
            omega = mass_spring_ring_spectrum(n, mass_kg=2, spring_constant_newtons_per_meter=8)["omega_by_k_rad_per_s"]
            self.assertEqual(omega[0], 0)
            self.assertAlmostEqual(sum(w*w for w in omega), 8*n, places=10)
            for k in range(1, n):
                self.assertEqual(omega[k], omega[n-k])
                v = [complex(math.cos(math.tau*k*j/n), math.sin(math.tau*k*j/n)) for j in range(n)]
                for j in range(n):
                    residual = 4*(2*v[j]-v[j-1]-v[(j+1)%n])-omega[k]**2*v[j]
                    self.assertLess(abs(residual), 4e-11)
        self.assertEqual(mass_spring_ring_spectrum(4)["omega_by_k_rad_per_s"][-2], 2.0)
        # κ/m may overflow or underflow although the frequency is representable.
        self.assertTrue(math.isfinite(mass_spring_ring_spectrum(3, mass_kg=1e-200, spring_constant_newtons_per_meter=1e200)["omega_by_k_rad_per_s"][1]))
        self.assertGreater(mass_spring_ring_spectrum(3, mass_kg=1e200, spring_constant_newtons_per_meter=1e-200)["omega_by_k_rad_per_s"][1], 0)

    def test_mass_spring_ring_motion_conserves_energy_and_shift(self) -> None:
        def energy(state, mass, spring):
            x, v = state["displacements_m"], state["velocities_mps"]
            return mass/2*sum(y*y for y in v)+spring/2*sum((x[j]-x[j-1])**2 for j in range(len(x)))

        for n in (3, 4, 6, 7):
            for k in range(n):
                args = dict(mass_kg=2, spring_constant_newtons_per_meter=8, amplitude_m=0.7, initial_modal_velocity_mps=-0.3, phase_rad=0.37)
                initial = mass_spring_ring_mode_state(n, k, 0, **args)
                for t in (0.01, 0.23, 2.0):
                    current = mass_spring_ring_mode_state(n, k, t, **args)
                    self.assertAlmostEqual(energy(current, 2, 8), energy(initial, 2, 8), places=11)
                    # Independently evaluate local acceleration using central time difference.
                    dt = 1e-5
                    before = mass_spring_ring_mode_state(n, k, t-dt, **args)
                    after = mass_spring_ring_mode_state(n, k, t+dt, **args)
                    shifted = mass_spring_ring_mode_state(n, k, t, **{**args, "phase_rad":0.37+math.tau*k/n})
                    x = current["displacements_m"]
                    for j in range(n):
                        self.assertAlmostEqual((after["velocities_mps"][j]-before["velocities_mps"][j])/(2*dt), 4*(x[j-1]-2*x[j]+x[(j+1)%n]), delta=2e-8)
                        self.assertAlmostEqual(shifted["displacements_m"][j], x[(j+1)%n], places=12)
        for k, spring in ((0, 1), (2, 0)):
            zero = mass_spring_ring_mode_state(4, k, 2, amplitude_m=1, initial_modal_velocity_mps=3, spring_constant_newtons_per_meter=spring)
            self.assertEqual(zero["omega_rad_per_s"], 0.0)
            self.assertEqual(zero["displacements_m"][0], 7.0)
            self.assertEqual(zero["velocities_mps"][0], 3.0)

    def test_mass_spring_ring_refuses_invalid_inputs(self) -> None:
        for n in (True, 2, 257, 4.5):
            with self.assertRaises(ValueError):
                mass_spring_ring_spectrum(n)
        for mass, spring in ((0,1),(-1,1),(1,-1),(1,math.nan),(math.inf,1),(True,1),(5e-324,1e308)):
            with self.assertRaises(ValueError):
                mass_spring_ring_spectrum(4, mass_kg=mass, spring_constant_newtons_per_meter=spring)
        for k, time in ((-1,0),(4,0),(True,0),(0,-1),(0,math.inf)):
            with self.assertRaises(ValueError):
                mass_spring_ring_mode_state(4,k,time)
        for name in ("amplitude_m","initial_modal_velocity_mps","phase_rad"):
            with self.assertRaises(ValueError):
                mass_spring_ring_mode_state(4,1,0,**{name: math.nan})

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
