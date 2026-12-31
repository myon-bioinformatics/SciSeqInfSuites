"""Unit tests for ssislib.inverse_cube_orbit_reference."""

import math
import unittest

from ssislib.inverse_cube_orbit_reference import (
    inverse_cube_orbit_outcome,
    inverse_cube_orbit_state,
)


class InverseCubeOrbitReferenceTests(unittest.TestCase):
    def test_initial_state(self) -> None:
        s0 = inverse_cube_orbit_state(0.0, vr0_mps=0.3)
        self.assertAlmostEqual(s0["r_m"], 1.0, places=12)
        self.assertAlmostEqual(s0["vr_mps"], 0.3, places=12)
        self.assertAlmostEqual(s0["specific_angular_momentum_m2_s"], 1.2, places=12)
        self.assertEqual(s0["regime"], "trigonometric")

    def test_energy_conserved_along_closed_form(self) -> None:
        for kwargs in (
            {},
            {"v_perp0_mps": 0.5},
            {"v_perp0_mps": 1.0, "vr0_mps": -0.1},
        ):
            e0 = inverse_cube_orbit_state(0.0, **kwargs)["specific_energy_j_per_kg"]
            for theta in (0.1, 0.7, 1.5):
                st = inverse_cube_orbit_state(theta, **kwargs)
                r = st["r_m"]
                h = st["specific_angular_momentum_m2_s"]
                energy = 0.5 * (st["vr_mps"] ** 2 + (h / r) ** 2) - 1.0 / (2.0 * r * r)
                self.assertAlmostEqual(energy, e0, places=10)
                self.assertAlmostEqual(st["specific_energy_j_per_kg"], e0, places=12)

    def test_trigonometric_regime_escapes_at_finite_theta(self) -> None:
        out = inverse_cube_orbit_outcome()
        self.assertEqual(out["regime"], "trigonometric")
        self.assertEqual(out["outcome"], "escape")
        self.assertEqual(out["bound_orbit_possible"], "no")
        # vr0 = 0: u = cos(alpha*theta)/r0, alpha = sqrt(1 - 1/1.44).
        alpha = math.sqrt(1.0 - 1.0 / 1.44)
        self.assertAlmostEqual(out["theta_escape_rad"], math.pi / (2.0 * alpha), places=12)
        with self.assertRaises(ValueError):
            inverse_cube_orbit_state(out["theta_escape_rad"] + 0.01)

    def test_hyperbolic_regime_spirals_in(self) -> None:
        out = inverse_cube_orbit_outcome(v_perp0_mps=0.5)
        self.assertEqual(out["regime"], "hyperbolic")
        self.assertEqual(out["outcome"], "spiral_fall")
        self.assertIsNone(out["theta_escape_rad"])
        radii = [
            inverse_cube_orbit_state(theta, v_perp0_mps=0.5)["r_m"]
            for theta in (0.0, 0.5, 1.0, 2.0)
        ]
        self.assertEqual(radii, sorted(radii, reverse=True))
        self.assertLess(radii[-1], 0.1)

    def test_hyperbolic_decaying_branch_escapes_asymptotically(self) -> None:
        # du0 = -beta*u0 exactly: u decays like exp(-beta*theta).
        out = inverse_cube_orbit_outcome(v_perp0_mps=0.5, vr0_mps=math.sqrt(3.0) / 2.0)
        self.assertEqual(out["outcome"], "escape")
        self.assertIsNone(out["theta_escape_rad"])

    def test_critical_regime(self) -> None:
        circle = inverse_cube_orbit_outcome(v_perp0_mps=1.0)
        self.assertEqual(circle["regime"], "critical")
        self.assertEqual(circle["outcome"], "unstable_circular")
        self.assertAlmostEqual(
            inverse_cube_orbit_state(3.0, v_perp0_mps=1.0)["r_m"], 1.0, places=12
        )
        fall = inverse_cube_orbit_outcome(v_perp0_mps=1.0, vr0_mps=-0.1)
        self.assertEqual(fall["outcome"], "spiral_fall")
        escape = inverse_cube_orbit_outcome(v_perp0_mps=1.0, vr0_mps=0.1)
        self.assertEqual(escape["outcome"], "escape")
        self.assertAlmostEqual(escape["theta_escape_rad"], 10.0, places=12)

    def test_turning_point(self) -> None:
        # Moving inward first (vr0 < 0) in the trigonometric regime:
        # r falls to a turning radius, then rises toward escape.
        out = inverse_cube_orbit_outcome(vr0_mps=-0.3)
        self.assertIsNotNone(out["r_turning_m"])
        self.assertLess(out["r_turning_m"], 1.0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            inverse_cube_orbit_state(-0.1)
        with self.assertRaises(ValueError):
            inverse_cube_orbit_state(0.0, k_m4_s2=0.0)
        with self.assertRaises(ValueError):
            inverse_cube_orbit_state(0.0, r0_m=-1.0)
        with self.assertRaises(ValueError):
            inverse_cube_orbit_state(0.0, v_perp0_mps=0.0)
        with self.assertRaises(ValueError):
            inverse_cube_orbit_state(math.nan)
        with self.assertRaises(ValueError):
            inverse_cube_orbit_outcome(v_perp0_mps=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
