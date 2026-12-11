"""Unit tests for University of Tokyo / Kyoto University closed-form science references."""

import math
import unittest

from ssislib.adiabatic_piston_reference import adiabatic_piston_small_oscillation
from ssislib.conductor_rail_reference import (
    conductor_rail_capacitor,
    conductor_rail_resistor,
)
from ssislib.michaelis_menten_reference import (
    michaelis_menten_state,
    michaelis_menten_time_to,
)
from ssislib.two_body_spring_reference import two_body_spring_state


class TestExamScienceReferences(unittest.TestCase):
    def test_two_body_spring_conservation_and_initial_state(self) -> None:
        s0 = two_body_spring_state(0.0)
        self.assertAlmostEqual(s0["x1_m"], 0.0, places=12)
        self.assertAlmostEqual(s0["x2_m"], 1.2, places=12)
        self.assertAlmostEqual(s0["v1_mps"], 3.0, places=12)
        self.assertAlmostEqual(s0["v2_mps"], 0.0, places=12)
        self.assertAlmostEqual(s0["v_cm_mps"], 1.0, places=12)

        s1 = two_body_spring_state(0.37)
        self.assertAlmostEqual(s1["total_energy_j"], s0["total_energy_j"], places=12)
        p0 = 1.0 * s0["v1_mps"] + 2.0 * s0["v2_mps"]
        p1 = 1.0 * s1["v1_mps"] + 2.0 * s1["v2_mps"]
        self.assertAlmostEqual(p1, p0, places=12)
        self.assertLessEqual(abs(s1["extension_m"]), s1["max_extension_m"] + 1e-12)

    def test_conductor_rail_resistor_energy_balance(self) -> None:
        res = conductor_rail_resistor(0.5)
        e0 = 0.5 * 0.2 * (5.0**2)
        self.assertAlmostEqual(
            res["kinetic_energy_j"] + res["joule_heat_j"], e0, places=12
        )
        self.assertGreater(res["tau_s"], 0.0)
        self.assertLess(res["velocity_mps"], 5.0)

    def test_conductor_rail_capacitor_energy_balance_and_terminal(self) -> None:
        res = conductor_rail_capacitor(0.5)
        e0 = 0.5 * 0.2 * (5.0**2)
        total = (
            res["kinetic_energy_j"]
            + res["capacitor_energy_j"]
            + res["joule_heat_j"]
        )
        self.assertAlmostEqual(total, e0, places=12)
        self.assertGreater(res["v_terminal_mps"], 0.0)
        self.assertLess(res["v_terminal_mps"], 5.0)

    def test_adiabatic_piston_small_oscillation(self) -> None:
        res = adiabatic_piston_small_oscillation(
            mass_kg=2.0, area_m2=0.01, p_eq_pa=1.0e5, x0_m=0.25, gamma=1.4
        )
        expected_k = 1.4 * 1.0e5 * 0.01 / 0.25
        expected_omega = math.sqrt(expected_k / 2.0)
        self.assertAlmostEqual(res["k_gas_n_per_m"], expected_k, places=9)
        self.assertAlmostEqual(res["omega_rad_s"], expected_omega, places=9)
        self.assertAlmostEqual(
            res["period_s"], 2.0 * math.pi / expected_omega, places=9
        )

    def test_michaelis_menten_time_to_and_state(self) -> None:
        t_half = michaelis_menten_time_to(0.5, s0=1.0, v_max=0.5, k_m=0.2)
        expected_t = ((1.0 - 0.5) + 0.2 * math.log(1.0 / 0.5)) / 0.5
        self.assertAlmostEqual(t_half, expected_t, places=12)

        state = michaelis_menten_state(t_half, s0=1.0, v_max=0.5, k_m=0.2)
        self.assertAlmostEqual(state["substrate"], 0.5, places=10)
        self.assertAlmostEqual(state["product"], 0.5, places=10)
        self.assertAlmostEqual(state["rate"], 0.5 * 0.5 / (0.2 + 0.5), places=10)

    def test_negative_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            two_body_spring_state(-0.1)
        with self.assertRaises(ValueError):
            two_body_spring_state(0.1, m1_kg=0.0)
        with self.assertRaises(ValueError):
            two_body_spring_state(float("nan"))
        with self.assertRaises(ValueError):
            conductor_rail_resistor(0.1, b_tesla=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            conductor_rail_capacitor(0.1, capacitance_f=-1.0)
        with self.assertRaises(ValueError):
            adiabatic_piston_small_oscillation(gamma=1.0)
        with self.assertRaises(ValueError):
            michaelis_menten_time_to(1.5, s0=1.0)
        with self.assertRaises(ValueError):
            michaelis_menten_state(-1.0)


if __name__ == "__main__":
    unittest.main()
