"""Unit tests for ssislib.magsafe_reference."""

import math
import unittest

from ssislib.magsafe_reference import magsafe_linearized_state


class MagSafeReferenceTests(unittest.TestCase):
    def test_initial_state_and_exact_energy_balance(self) -> None:
        s0 = magsafe_linearized_state(0.0, r0_mm=2.5, theta0_rad=0.12)
        self.assertAlmostEqual(s0["r_mm"], 2.5, places=12)
        self.assertAlmostEqual(s0["theta_rad"], 0.12, places=12)
        self.assertAlmostEqual(s0["vr_mm_s"], 0.0, places=12)
        self.assertAlmostEqual(s0["omega_rad_s"], 0.0, places=12)
        self.assertAlmostEqual(s0["dissipated_energy"], 0.0, places=12)
        self.assertAlmostEqual(s0["energy_residual"], 0.0, places=12)

    def test_undamped_energy_conservation(self) -> None:
        e0 = magsafe_linearized_state(0.0, radial_damping=0.0, angular_damping=0.0)
        total0 = e0["kinetic_energy"] + e0["potential_energy"]
        for t in (0.1, 0.5, 1.3, 4.0):
            st = magsafe_linearized_state(t, radial_damping=0.0, angular_damping=0.0)
            self.assertAlmostEqual(st["kinetic_energy"] + st["potential_energy"], total0, places=10)
            self.assertAlmostEqual(st["dissipated_energy"], 0.0, places=10)

    def test_damped_convergence_and_monotonic_dissipation(self) -> None:
        prev_diss = -1.0
        for t in (0.0, 0.2, 0.6, 1.5, 4.0):
            st = magsafe_linearized_state(t)
            self.assertGreaterEqual(st["dissipated_energy"], prev_diss - 1e-12)
            prev_diss = st["dissipated_energy"]
        late = magsafe_linearized_state(20.0)
        self.assertLess(abs(late["r_mm"]), 1e-3)
        self.assertLess(abs(late["theta_rad"]), 1e-3)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            magsafe_linearized_state(-0.1)
        with self.assertRaises(ValueError):
            magsafe_linearized_state(0.5, mass_kg=0.0)
        with self.assertRaises(ValueError):
            magsafe_linearized_state(0.5, radial_scale_mm=-1.0)
        with self.assertRaises(ValueError):
            magsafe_linearized_state(math.nan)
        with self.assertRaises(ValueError):
            magsafe_linearized_state(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
