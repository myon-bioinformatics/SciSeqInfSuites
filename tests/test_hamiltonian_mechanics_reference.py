"""Tests for ssislib.hamiltonian_mechanics_reference."""

import math
import unittest

from ssislib.hamiltonian_mechanics_reference import (
    sho_hamilton_jacobi_residual,
    sho_hamiltonian,
    sho_phase_orbit,
    thin_optics_snell_identity,
)


class HamiltonianMechanicsReferenceTests(unittest.TestCase):
    def test_hamilton_equations_for_sho(self) -> None:
        row = sho_hamiltonian(0.5, 1.5, mass_kg=2.0, stiffness_newtons_per_meter=8.0)
        self.assertAlmostEqual(row["q_dot_mps"], 1.5 / 2.0, places=15)
        self.assertAlmostEqual(row["p_dot_n"], -8.0 * 0.5, places=15)
        self.assertAlmostEqual(
            row["hamiltonian_j"],
            (1.5 * 1.5) / (2.0 * 2.0) + 0.5 * 8.0 * 0.5 * 0.5,
            places=15,
        )
        self.assertAlmostEqual(row["omega_rad_s"], 2.0, places=15)

    def test_phase_orbit_conserves_hamiltonian(self) -> None:
        orbit = sho_phase_orbit(energy_j=2.0, mass_kg=1.0, stiffness_newtons_per_meter=4.0, samples=12)
        self.assertAlmostEqual(float(orbit["hamiltonian_spread_j"]), 0.0, places=12)
        self.assertEqual(len(orbit["points"]), 12)
        for point in orbit["points"]:
            self.assertAlmostEqual(point["hamiltonian_j"], 2.0, places=12)

    def test_hamilton_jacobi_residual_vanishes(self) -> None:
        for q in (-0.5, -0.1, 0.0, 0.25, 0.7):
            row = sho_hamilton_jacobi_residual(q, 0.3, energy_j=2.0, mass_kg=1.0, stiffness_newtons_per_meter=4.0)
            self.assertAlmostEqual(row["hamilton_jacobi_residual_j"], 0.0, places=12)
            self.assertAlmostEqual(row["hamiltonian_on_characteristic_j"], 2.0, places=12)

    def test_snell_reuses_fermat_reference(self) -> None:
        row = thin_optics_snell_identity()
        self.assertLess(row["snell_residual"], 1.0e-10)
        self.assertIn("optical_path_m", row)

    def test_stiffness_name_and_domain(self) -> None:
        for function, args in (
                (sho_hamiltonian, (0.5, 1.5)),
                (sho_phase_orbit, ()),
                (sho_hamilton_jacobi_residual, (0.5, 0.3))):
            with self.subTest(function=function.__name__):
                with self.assertRaises(TypeError):
                    function(*args, spring_k=4.0)
                for stiffness in (0.0, -1.0, math.inf, math.nan):
                    with self.subTest(stiffness=stiffness), self.assertRaisesRegex(
                            ValueError, "stiffness_newtons_per_meter"):
                        function(*args, stiffness_newtons_per_meter=stiffness)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sho_hamiltonian(0.0, 0.0, mass_kg=0.0)
        with self.assertRaises(ValueError):
            sho_hamiltonian(math.inf, 0.0)
        with self.assertRaises(ValueError):
            sho_phase_orbit(energy_j=-1.0)
        with self.assertRaises(ValueError):
            sho_phase_orbit(samples=2)
        with self.assertRaises(ValueError):
            sho_hamilton_jacobi_residual(10.0, 0.0, energy_j=2.0, stiffness_newtons_per_meter=4.0)
        with self.assertRaises(ValueError):
            thin_optics_snell_identity(n1=0.0)


if __name__ == "__main__":
    unittest.main()
