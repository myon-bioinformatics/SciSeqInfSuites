"""Scientific acceptance of occupation, Debye, Ising, and Arrhenius closed forms."""

import math, unittest

from ssislib.activation_reference import (
    arrhenius_activation_energy,
    arrhenius_pre_exponential,
    arrhenius_rate_constant,
)
from ssislib.debye_solid_reference import (
    debye_low_temperature_energy,
    debye_low_temperature_heat_capacity,
)
from ssislib.exam_science_catalog import arrhenius_kinetics, solve_exam_reference
from ssislib.exam_science_common import R_GAS
from ssislib.ising_chain_reference import (
    ising_chain_energy_per_spin,
    ising_chain_free_energy_per_spin,
)
from ssislib.kinetic_theory_reference import K_BOLTZMANN
from ssislib.nernst_cell_reference import electrochemical_gibbs_energy, nernst_concentration_cell
from ssislib.quantum_occupation_reference import (
    bose_einstein_occupation,
    fermi_dirac_occupation_probability,
)


class QuantumDebyeIsingActivationTests(unittest.TestCase):
    def test_occupation_limits_and_exam_fermi(self):
        self.assertAlmostEqual(fermi_dirac_occupation_probability(0.0, 0.0, 300.0), 0.5, places=15)
        self.assertEqual(fermi_dirac_occupation_probability(1.0e-18, 0.0, 1.0), 0.0)
        exam = solve_exam_reference("fermi_dirac_occupation", energy_ev=0.0, fermi_ev=0.0)
        self.assertAlmostEqual(exam["occupation_probability"], 0.5, places=12)
        occupation = bose_einstein_occupation(2.0e-21, 0.0, 300.0)
        reduced = 2.0e-21 / (K_BOLTZMANN * 300.0)
        self.assertAlmostEqual(occupation, 1.0 / math.expm1(reduced), places=12)

    def test_debye_energy_is_integral_of_heat_capacity_limit(self):
        energy = debye_low_temperature_energy(1.0, 10.0, 400.0)
        capacity = debye_low_temperature_heat_capacity(1.0, 10.0, 400.0)
        self.assertAlmostEqual(energy, capacity * 10.0 / 4.0, places=12)
        self.assertGreater(energy, 0.0)

    def test_ising_zero_coupling_and_low_temperature(self):
        free_energy = ising_chain_free_energy_per_spin(0.0, 300.0)
        self.assertAlmostEqual(free_energy, -K_BOLTZMANN * 300.0 * math.log(2.0), places=18)
        self.assertEqual(ising_chain_energy_per_spin(0.0, 300.0), 0.0)
        coupling = 1.0e-21
        self.assertLess(ising_chain_energy_per_spin(coupling, 1.0), -0.9 * coupling)
        cold = 1.0e-6
        for signed in (coupling, -coupling):
            free_energy = ising_chain_free_energy_per_spin(signed, cold)
            self.assertTrue(math.isfinite(free_energy))
            self.assertAlmostEqual(free_energy, -abs(signed), delta=1.0e-26)
            self.assertEqual(
                ising_chain_free_energy_per_spin(signed, cold),
                ising_chain_free_energy_per_spin(-signed, cold),
            )

    def test_arrhenius_round_trip_and_exam(self):
        rate = arrhenius_rate_constant(1.0e12, 50000.0, 300.0)
        recovered = arrhenius_activation_energy(rate, 300.0, arrhenius_rate_constant(1.0e12, 50000.0, 320.0), 320.0)
        self.assertAlmostEqual(recovered, 50000.0, places=6)
        self.assertAlmostEqual(arrhenius_pre_exponential(rate, 50000.0, 300.0), 1.0e12, delta=1.0e3)
        exam = arrhenius_kinetics()
        self.assertAlmostEqual(
            exam["activation_energy_j_per_mol"],
            arrhenius_activation_energy(1.0e-3, 300.0, 4.0e-3, 320.0),
            places=9,
        )
        cell = nernst_concentration_cell()
        self.assertAlmostEqual(
            cell["delta_g_j_per_mol"],
            electrochemical_gibbs_energy(2, cell["e_cell_v"]),
            places=12,
        )
        self.assertEqual(R_GAS, 6.02214076e23 * 1.380649e-23)  # N_A·k_B（SI 2019 の定義値の積）

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            bose_einstein_occupation(0.0, 0.0, 300.0)
        with self.assertRaises(ValueError):
            fermi_dirac_occupation_probability(0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            debye_low_temperature_energy(1.0, 10.0, 0.0)
        with self.assertRaises(ValueError):
            ising_chain_free_energy_per_spin(1.0e-21, 0.0)
        with self.assertRaises(ValueError):
            arrhenius_activation_energy(1.0, 300.0, 2.0, 300.0)
        with self.assertRaises(ValueError):
            electrochemical_gibbs_energy(0, 1.0)


if __name__ == "__main__":
    unittest.main()
