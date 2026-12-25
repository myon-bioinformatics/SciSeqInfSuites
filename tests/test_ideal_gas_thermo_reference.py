"""Scientific acceptance of ideal-gas thermodynamic closed forms."""

import math
from importlib import import_module
from decimal import Decimal
import unittest

from ssislib import exam_science_common as si
from ssislib.exam_science_common import R_GAS
from ssislib.ideal_gas_thermo_reference import (
    adiabatic_pressure,
    adiabatic_temperature,
    first_law_internal_energy_change,
    ideal_gas_enthalpy,
    ideal_gas_heat_capacity_energy,
    ideal_gas_internal_energy,
    ideal_gas_molar_cp,
    ideal_gas_molar_cv,
    ideal_gas_moles,
    ideal_gas_pressure,
    ideal_gas_temperature,
    ideal_gas_volume,
    isobaric_work_by_system,
    mayer_cp_minus_cv,
    reversible_adiabatic_ideal_gas,
    reversible_isobaric_ideal_gas,
    reversible_isochoric_ideal_gas,
    reversible_isothermal_ideal_gas,
)


class IdealGasThermoReferenceTests(unittest.TestCase):
    def test_shared_si_constant_owner(self):
        # Existing public names are references to the canonical value, not
        # separate decimal literals (which could drift again).
        for name in (
            "exam_science_catalog", "exam_science_wave_wien_cantilever",
            "atmospheric_profile_reference", "donnan_equilibrium_reference",
            "kinetic_theory_reference", "nernst_cell_reference",
            "osmotic_pressure_reference", "thermal_runaway_reference",
            "ultracentrifuge_reference", "van_der_waals_reference",
        ):
            with self.subTest(module=name):
                self.assertIs(import_module(f"ssislib.{name}").R_GAS, si.R_GAS)
        for name, field in (
            ("nernst_cell_reference", "FARADAY"),
            ("donnan_equilibrium_reference", "FARADAY_C_PER_MOL"),
            ("electrochemistry", "FARADAY_C_PER_MOL"),
            ("exam_science_catalog", "FARADAY_C_PER_MOL"),
            ("exam_science_wave_wien_cantilever", "FARADAY_C_PER_MOL"),
        ):
            with self.subTest(module=name):
                self.assertIs(getattr(import_module(f"ssislib.{name}"), field), si.FARADAY_C_PER_MOL)
        self.assertIs(import_module("ssislib.electrochemistry").GAS_CONSTANT_J_PER_MOL_K, si.R_GAS)
        for name in (
            "kinetic_theory_reference", "plasma_oscillation_reference",
            "exam_science_wave_rayleigh_shockley", "exam_science_wave_induced_loop_jeans",
            "exam_science_wave_helmholtz_lithosphere",
        ):
            with self.subTest(module=name):
                self.assertIs(import_module(f"ssislib.{name}").K_BOLTZMANN, si.K_BOLTZMANN)

    def test_si_defining_constants_and_ideal_gas_pressure(self):
        # Independent decimal SI defining constants, not derived from the
        # binary64 values under test. Pressure uses mol, K, m³ -> Pa.
        exact_r = Decimal("1.380649e-23") * Decimal("6.02214076e23")
        self.assertEqual(R_GAS, float(exact_r))
        for n, temperature, volume in (
            ("1", "273.15", "0.022414"),
            ("2", "300", "0.05"),
            ("0.125", "350", "0.001"),
        ):
            with self.subTest(n=n, temperature=temperature, volume=volume):
                expected = float(Decimal(n) * exact_r * Decimal(temperature) / Decimal(volume))
                pressure = ideal_gas_pressure(float(n), float(temperature), float(volume))
                self.assertLessEqual(abs(pressure - expected), 2 * math.ulp(expected))
                self.assertNotEqual(pressure, float(n) * 8.314462618 * float(temperature) / float(volume))

    def test_ideal_gas_solvers_recover_each_variable(self):
        n, temperature, volume = 2.0, 300.0, 0.05
        pressure = ideal_gas_pressure(n, temperature, volume)
        self.assertAlmostEqual(pressure, n * R_GAS * temperature / volume, places=12)
        self.assertAlmostEqual(ideal_gas_volume(n, temperature, pressure), volume, places=12)
        self.assertAlmostEqual(ideal_gas_moles(pressure, volume, temperature), n, places=12)
        self.assertAlmostEqual(ideal_gas_temperature(pressure, volume, n), temperature, places=12)

    def test_first_law_convention_q_minus_w(self):
        self.assertAlmostEqual(first_law_internal_energy_change(10.0, 4.0), 6.0, places=15)
        self.assertAlmostEqual(first_law_internal_energy_change(-3.0, -5.0), 2.0, places=15)
        # Heat absorbed and work done by the system of equal size leave ΔU = 0.
        self.assertEqual(first_law_internal_energy_change(7.0, 7.0), 0.0)

    def test_isothermal_q_equals_w_and_delta_u_zero(self):
        n, temperature, volume1, volume2 = 1.0, 300.0, 0.02, 0.04
        state = reversible_isothermal_ideal_gas(n, temperature, volume1, volume2)
        expected_w = n * R_GAS * temperature * math.log(volume2 / volume1)
        self.assertEqual(state["delta_u_j"], 0.0)
        self.assertAlmostEqual(state["work_by_system_j"], expected_w, places=12)
        self.assertAlmostEqual(state["heat_j"], state["work_by_system_j"], places=15)
        self.assertGreater(state["work_by_system_j"], 0.0)
        compression = reversible_isothermal_ideal_gas(n, temperature, volume2, volume1)
        self.assertLess(compression["work_by_system_j"], 0.0)
        self.assertAlmostEqual(
            first_law_internal_energy_change(state["heat_j"], state["work_by_system_j"]),
            0.0,
            places=15,
        )

    def test_adiabatic_invariants_and_first_law_work(self):
        n, temperature1, volume1, volume2, gamma = 1.0, 300.0, 0.02, 0.04, 1.4
        state = reversible_adiabatic_ideal_gas(n, temperature1, volume1, volume2, gamma)
        self.assertEqual(state["heat_j"], 0.0)
        temperature2 = adiabatic_temperature(temperature1, volume1, volume2, gamma)
        self.assertAlmostEqual(state["temperature2_k"], temperature2, places=12)
        self.assertAlmostEqual(
            temperature1 * volume1 ** (gamma - 1.0),
            temperature2 * volume2 ** (gamma - 1.0),
            places=10,
        )
        pressure2 = adiabatic_pressure(state["pressure1_pa"], volume1, volume2, gamma)
        self.assertAlmostEqual(state["pressure2_pa"], pressure2, places=10)
        self.assertAlmostEqual(
            state["pressure1_pa"] * volume1 ** gamma,
            state["pressure2_pa"] * volume2 ** gamma,
            places=8,
        )
        self.assertAlmostEqual(
            state["work_by_system_j"],
            -state["delta_u_j"],
            places=12,
        )
        self.assertAlmostEqual(
            first_law_internal_energy_change(0.0, state["work_by_system_j"]),
            state["delta_u_j"],
            places=12,
        )
        self.assertLess(state["delta_u_j"], 0.0)
        self.assertGreater(state["work_by_system_j"], 0.0)

    def test_mayer_and_equipartition(self):
        gamma = 1.4
        cv = ideal_gas_molar_cv(gamma)
        cp = ideal_gas_molar_cp(gamma)
        self.assertAlmostEqual(cv, R_GAS / (gamma - 1.0), places=12)
        self.assertAlmostEqual(cp, gamma * cv, places=12)
        self.assertAlmostEqual(mayer_cp_minus_cv(gamma), R_GAS, places=12)
        self.assertAlmostEqual(ideal_gas_internal_energy(1.0, 300.0, 3.0), 1.5 * R_GAS * 300.0, places=9)
        isochoric = reversible_isochoric_ideal_gas(1.0, cv, 300.0, 310.0)
        self.assertEqual(isochoric["work_by_system_j"], 0.0)
        self.assertAlmostEqual(isochoric["heat_j"], cv * 10.0, places=12)
        isobaric = reversible_isobaric_ideal_gas(1.0, gamma, 300.0, 310.0)
        self.assertAlmostEqual(isobaric["heat_j"], cp * 10.0, places=12)
        self.assertAlmostEqual(isobaric["work_by_system_j"], R_GAS * 10.0, places=12)
        self.assertAlmostEqual(isobaric["delta_u_j"], cv * 10.0, places=12)
        self.assertAlmostEqual(
            ideal_gas_heat_capacity_energy(2.0, cp, -5.0),
            -10.0 * cp,
            places=12,
        )
        self.assertAlmostEqual(isobaric_work_by_system(1.0e5, 0.002), 200.0, places=12)
        internal = ideal_gas_internal_energy(1.0, 300.0, 3.0)
        volume = ideal_gas_volume(1.0, 300.0, 1.0e5)
        self.assertAlmostEqual(
            ideal_gas_enthalpy(internal, 1.0e5, volume),
            internal + 1.0e5 * volume,
            places=9,
        )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            ideal_gas_pressure(1.0, 300.0, 0.0)
        with self.assertRaises(ValueError):
            ideal_gas_volume(1.0, -300.0, 1.0e5)
        with self.assertRaises(ValueError):
            ideal_gas_moles(1.0e5, 0.02, 0.0)
        with self.assertRaises(ValueError):
            first_law_internal_energy_change(float("nan"), 1.0)
        with self.assertRaises(ValueError):
            reversible_isothermal_ideal_gas(1.0, 300.0, 0.02, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            adiabatic_temperature(300.0, 0.02, 0.04, 1.0)
        with self.assertRaises(ValueError):
            adiabatic_pressure(1.0e5, 0.02, 0.04, 0.9)
        with self.assertRaises(ValueError):
            reversible_adiabatic_ideal_gas(1.0, 300.0, 0.02, 0.04, 1.0)
        with self.assertRaises(ValueError):
            ideal_gas_molar_cv(1.0)
        with self.assertRaises(ValueError):
            ideal_gas_internal_energy(1.0, 300.0, 0.0)
        with self.assertRaises(ValueError):
            reversible_isochoric_ideal_gas(1.0, 0.0, 300.0, 310.0)
        with self.assertRaises(ValueError):
            reversible_isobaric_ideal_gas(1.0, 1.0, 300.0, 310.0)
        with self.assertRaises(ValueError):
            isobaric_work_by_system(0.0, 0.01)
        with self.assertRaises(ValueError):
            ideal_gas_enthalpy(1.0, 1.0e5, 0.0)


if __name__ == "__main__":
    unittest.main()
