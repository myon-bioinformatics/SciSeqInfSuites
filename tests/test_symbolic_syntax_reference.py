"""Scientific acceptance of The Symbolic Syntax closed-form reference."""

from __future__ import annotations

import math
import unittest

from ssislib.symbolic_syntax_reference import (
    GLUON_COLOUR_STATES,
    M_H_GEV,
    M_W_GEV,
    M_Z_GEV,
    PROTON_MASS_HIGGS_FRACTION,
    QUARK_CHARGE,
    SYMBOL_CATALOG,
    hamiltonian,
    higgs_potential,
    higgs_vev,
    lagrangian,
    nucleon_charge,
    photon_speed_mps,
    symbol_by_id,
    wavelength_m,
    wavenumber_per_m,
)


class SymbolicSyntaxReferenceTests(unittest.TestCase):
    def test_proton_neutron_charge_identities(self) -> None:
        self.assertAlmostEqual(nucleon_charge("uud"), 1.0, places=15)
        self.assertAlmostEqual(nucleon_charge("udd"), 0.0, places=15)
        self.assertAlmostEqual(nucleon_charge("UUD"), 1.0, places=15)
        self.assertAlmostEqual(QUARK_CHARGE["u"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(QUARK_CHARGE["d"], -1.0 / 3.0, places=15)
        self.assertAlmostEqual(QUARK_CHARGE["c"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(QUARK_CHARGE["s"], -1.0 / 3.0, places=15)
        self.assertAlmostEqual(QUARK_CHARGE["t"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(QUARK_CHARGE["b"], -1.0 / 3.0, places=15)

    def test_lagrangian_hamiltonian_identities(self) -> None:
        t, v = 3.5, -1.25
        L = lagrangian(t, v)
        H = hamiltonian(t, v)
        self.assertAlmostEqual(L, t - v, places=15)
        self.assertAlmostEqual(H, t + v, places=15)
        self.assertAlmostEqual(H - L, 2.0 * v, places=15)
        self.assertAlmostEqual(H + L, 2.0 * t, places=15)

    def test_wavelength_wavenumber_round_trip(self) -> None:
        for k in (0.25, -1.5, 2.0 * math.pi, 10.0):
            lam = wavelength_m(k)
            self.assertAlmostEqual(lam * k, 2.0 * math.pi, places=12)
            self.assertAlmostEqual(wavenumber_per_m(lam), k, places=12)
        for lam in (0.5, -2.0, math.pi):
            k = wavenumber_per_m(lam)
            self.assertAlmostEqual(wavelength_m(k), lam, places=12)

    def test_photon_speed_near_si_exact(self) -> None:
        c = photon_speed_mps()
        self.assertAlmostEqual(c / 299792458.0, 1.0, places=8)

    def test_catalog_length_and_key_fields(self) -> None:
        self.assertEqual(len(SYMBOL_CATALOG), 10)
        kinds = {"mechanics", "gauge", "constant", "particle", "wave"}
        ids = [entry["id"] for entry in SYMBOL_CATALOG]
        self.assertEqual(len(ids), len(set(ids)))
        for entry in SYMBOL_CATALOG:
            self.assertIn("symbol", entry)
            self.assertIn("name", entry)
            self.assertIn("kind", entry)
            self.assertIn(entry["kind"], kinds)
            self.assertEqual(symbol_by_id(entry["id"])["name"], entry["name"])

        gluon = symbol_by_id("g")
        self.assertEqual(gluon["colour_states"], GLUON_COLOUR_STATES)
        self.assertEqual(gluon["spin"], 1)
        self.assertEqual(gluon["mass_gev"], 0.0)

        weak = symbol_by_id("W±,Z⁰")
        self.assertEqual(weak["mass_w_gev"], M_W_GEV)
        self.assertEqual(weak["mass_z_gev"], M_Z_GEV)

        higgs = symbol_by_id("Higgs")
        self.assertEqual(higgs["mass_gev"], M_H_GEV)
        self.assertEqual(higgs["spin"], 0)
        self.assertEqual(higgs["proton_mass_higgs_fraction"], PROTON_MASS_HIGGS_FRACTION)
        self.assertAlmostEqual(PROTON_MASS_HIGGS_FRACTION, 0.01, places=12)

    def test_higgs_vev_is_critical_point(self) -> None:
        mu2, lam = 4.0, 1.0
        vev = higgs_vev(mu2, lam)
        self.assertAlmostEqual(vev, 2.0, places=15)
        # Analytic derivative: dV/dφ = −μ² φ + λ φ³.
        for phi in (vev, -vev):
            dV = -mu2 * phi + lam * phi**3
            self.assertAlmostEqual(dV, 0.0, places=12)
            # Finite-difference check around the VEV.
            h = 1.0e-6
            num = (higgs_potential(phi + h, mu2=mu2, lam=lam) - higgs_potential(phi - h, mu2=mu2, lam=lam)) / (
                2.0 * h
            )
            self.assertAlmostEqual(num, 0.0, places=6)
        # Minimum of V at ±vev is below V(0)=0.
        self.assertLess(higgs_potential(vev, mu2=mu2, lam=lam), 0.0)
        self.assertAlmostEqual(
            higgs_potential(vev, mu2=mu2, lam=lam),
            higgs_potential(-vev, mu2=mu2, lam=lam),
            places=15,
        )

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            nucleon_charge("uux")
        with self.assertRaises(ValueError):
            nucleon_charge("")
        with self.assertRaises(ValueError):
            nucleon_charge(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lagrangian(float("inf"), 1.0)
        with self.assertRaises(ValueError):
            hamiltonian(1.0, float("nan"))
        with self.assertRaises(ValueError):
            wavelength_m(0.0)
        with self.assertRaises(ValueError):
            wavenumber_per_m(0.0)
        with self.assertRaises(ValueError):
            wavelength_m(float("inf"))
        with self.assertRaises(ValueError):
            higgs_potential(1.0, mu2=-1.0, lam=1.0)
        with self.assertRaises(ValueError):
            higgs_vev(1.0, lam=0.0)
        with self.assertRaises(ValueError):
            symbol_by_id("not-a-symbol")
        with self.assertRaises(ValueError):
            symbol_by_id("")


if __name__ == "__main__":
    unittest.main()
