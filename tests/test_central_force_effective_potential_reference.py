"""Unit tests for ssislib.central_force_effective_potential_reference."""

import math
import unittest

from ssislib.central_force_effective_potential_reference import (
    central_force_circular_orbit,
    central_force_effective_potential,
    central_force_effective_potential_curve,
    central_force_turning_points,
)


class CentralForceEffectivePotentialTests(unittest.TestCase):
    def test_inverse_square_values(self) -> None:
        # k=1, h=0.5, r=1: V=-1, centrifugal=0.125.
        state = central_force_effective_potential(1.0, exponent=2.0, h_m2_s=0.5)
        self.assertAlmostEqual(state["potential_j_per_kg"], -1.0, places=12)
        self.assertAlmostEqual(state["centrifugal_j_per_kg"], 0.125, places=12)
        self.assertAlmostEqual(
            state["effective_potential_j_per_kg"], -0.875, places=12
        )

    def test_inverse_cube_is_single_inverse_square_term(self) -> None:
        # n=3: V_eff = (h^2 - k) / (2 r^2); h=0.5, k=1 -> -0.375 / r^2.
        for r in (0.5, 1.0, 2.0):
            state = central_force_effective_potential(r, exponent=3.0, h_m2_s=0.5)
            self.assertAlmostEqual(
                state["effective_potential_j_per_kg"], -0.375 / (r * r), places=12
            )

    def test_log_potential_at_exponent_one(self) -> None:
        state = central_force_effective_potential(math.e, exponent=1.0, h_m2_s=0.0)
        self.assertAlmostEqual(state["potential_j_per_kg"], 1.0, places=12)

    def test_circular_orbit_stability_split(self) -> None:
        # n=2, k=1, h=0.5: r_circ = h^2/k = 0.25, V_eff = -2 (minimum).
        circ = central_force_circular_orbit(exponent=2.0, h_m2_s=0.5)
        self.assertAlmostEqual(circ["r_circular_m"], 0.25, places=12)
        self.assertEqual(circ["stability"], "stable")
        self.assertAlmostEqual(circ["effective_potential_j_per_kg"], -2.0, places=12)
        # Neighbouring radii sit above the minimum.
        for r in (0.2, 0.3):
            self.assertGreater(
                central_force_effective_potential(r, exponent=2.0, h_m2_s=0.5)[
                    "effective_potential_j_per_kg"
                ],
                -2.0,
            )
        self.assertEqual(
            central_force_circular_orbit(exponent=3.0, h_m2_s=0.5)["stability"],
            "degenerate_monotone",
        )
        self.assertEqual(
            central_force_circular_orbit(exponent=3.0, h_m2_s=1.0)["stability"],
            "degenerate_flat",
        )
        self.assertEqual(
            central_force_circular_orbit(exponent=4.0, h_m2_s=0.5)["stability"],
            "unstable",
        )
        self.assertEqual(
            central_force_circular_orbit(exponent=2.0, h_m2_s=0.0)["stability"],
            "none_radial_fall",
        )

    def test_bound_inverse_square_turning_points(self) -> None:
        # Workshop default initial condition: r0=1, vr0=0, v_perp=0.5, k=1
        # gives E = 0.125 - 1 = -0.875 and h = 0.5.  r=1 is apoapsis; the
        # other root of E r^2 + r - 0.125 = 0 is periapsis 1/7.
        out = central_force_turning_points(
            exponent=2.0, h_m2_s=0.5, energy_j_per_kg=-0.875
        )
        self.assertEqual(out["classification"], "bound_between_turning_points")
        self.assertAlmostEqual(out["turning_radii_m"][0], 1.0 / 7.0, places=12)
        self.assertAlmostEqual(out["turning_radii_m"][1], 1.0, places=12)
        for r in out["turning_radii_m"]:
            self.assertAlmostEqual(
                central_force_effective_potential(r, exponent=2.0, h_m2_s=0.5)[
                    "effective_potential_j_per_kg"
                ],
                -0.875,
                places=12,
            )

    def test_unbound_and_below_minimum_inverse_square(self) -> None:
        out = central_force_turning_points(
            exponent=2.0, h_m2_s=0.5, energy_j_per_kg=0.5
        )
        self.assertEqual(out["classification"], "single_turning_point")
        self.assertEqual(len(out["turning_radii_m"]), 1)
        # E below the circular minimum (-2) is impossible motion.
        out = central_force_turning_points(
            exponent=2.0, h_m2_s=0.5, energy_j_per_kg=-3.0
        )
        self.assertEqual(out["classification"], "no_turning_point")
        self.assertEqual(out["turning_radii_m"], [])

    def test_near_parabolic_turning_points_do_not_lose_the_small_root(self) -> None:
        # Independently evaluate the original quadratic with high precision.
        # In float arithmetic its cancelling numerator can vanish altogether.
        from decimal import Decimal, localcontext

        with localcontext() as precise:
            precise.prec = 90
            for k in (0.25, 1.0, 4.0):
                for h in (-0.5, 0.5, 2.0):
                    for energy in (-1e-12, -1e-16, -1e-20, 0.0, 1e-20, 1e-16, 1e-12):
                        with self.subTest(k=k, h=h, energy=energy):
                            dk, dh, de = map(Decimal.from_float, (k, h, energy))
                            if de == 0:
                                expected = [dh * dh / (2 * dk)]
                            else:
                                disc = (dk * dk + 2 * de * dh * dh).sqrt()
                                expected = sorted(r for r in ((-dk - disc) / (2 * de),
                                                              (-dk + disc) / (2 * de)) if r > 0)
                            out = central_force_turning_points(exponent=2.0, k=k, h_m2_s=h,
                                                               energy_j_per_kg=energy)
                            roots = out["turning_radii_m"]
                            self.assertEqual(len(roots), len(expected))
                            self.assertEqual(roots, sorted(roots))
                            self.assertEqual(out["classification"], "bound_between_turning_points" if energy < 0
                                             else "single_turning_point")
                            for actual, exact in zip(roots, expected, strict=True):
                                self.assertTrue(math.isfinite(actual))
                                self.assertTrue(math.isclose(actual, float(exact), rel_tol=5e-15, abs_tol=0.0),
                                                (actual, exact))
                                # Scale the quadratic residual by its terms, avoiding
                                # cancellation in V_eff at a near-parabolic root.
                                dr = Decimal.from_float(actual)
                                terms = de * dr * dr, dk * dr, -dh * dh / 2
                                self.assertLessEqual(abs(sum(terms)), Decimal("5e-15") * sum(map(abs, terms)))

        curve = central_force_effective_potential_curve(41, exponent=2.0, h_m2_s=0.5,
                                                        energy_j_per_kg=-1e-16)
        self.assertEqual(curve["turning_radii_m"], [0.125, 1e16])
        self.assertEqual(curve["classification"], "bound_between_turning_points")

    def test_turning_root_degenerate_and_invalid_controls(self) -> None:
        # Preserve the existing repeated circular radius and radial h=0
        # contract, and the exponent-3/general-exponent behavior.
        for h, energy, roots, classification in (
            (0.5, -2.0, [0.25, 0.25], "bound_between_turning_points"),
            (0.5, -3.0, [], "no_turning_point"),
            (0.0, -0.5, [2.0], "single_turning_point"),
            (0.0, 0.0, [], "no_turning_point"),
            (0.0, 0.5, [], "no_turning_point"),
        ):
            with self.subTest(h=h, energy=energy):
                out = central_force_turning_points(exponent=2.0, h_m2_s=h, energy_j_per_kg=energy)
                self.assertEqual((out["turning_radii_m"], out["classification"]), (roots, classification))
        for bad in ({"energy_j_per_kg": math.nan}, {"energy_j_per_kg": math.inf},
                    {"h_m2_s": math.inf}, {"k": 0.0}, {"exponent": 2.5}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                central_force_turning_points(**bad)

    def test_inverse_cube_turning_point_matches_regime(self) -> None:
        # h=0.5 < sqrt(k): E = -0.375 at r=1 is the single turning radius;
        # inside it E > V_eff everywhere (spiral fall, no inner barrier).
        out = central_force_turning_points(
            exponent=3.0, h_m2_s=0.5, energy_j_per_kg=-0.375
        )
        self.assertEqual(out["classification"], "single_turning_point")
        self.assertAlmostEqual(out["turning_radii_m"][0], 1.0, places=12)
        # h=1.2 > sqrt(k) with E<0: no turning point (escape regime).
        out = central_force_turning_points(
            exponent=3.0, h_m2_s=1.2, energy_j_per_kg=-0.28
        )
        self.assertEqual(out["classification"], "no_turning_point")

    def test_curve_samples_and_forbidden_band(self) -> None:
        curve = central_force_effective_potential_curve(
            41, exponent=2.0, h_m2_s=0.5, energy_j_per_kg=-0.875
        )
        samples = curve["samples"]
        self.assertEqual(len(samples), 41)
        self.assertAlmostEqual(samples[0]["r_m"], 0.2, places=12)
        self.assertAlmostEqual(samples[-1]["r_m"], 3.0, places=12)
        # Beyond apoapsis (r=1) the radial kinetic energy is negative.
        beyond = [s for s in samples if s["r_m"] > 1.0]
        self.assertTrue(
            all(s["radial_kinetic_j_per_kg"] < 0.0 for s in beyond)
        )
        self.assertTrue(
            all(s["energy_j_per_kg"] == -0.875 for s in samples)
        )
        self.assertEqual(curve["classification"], "bound_between_turning_points")

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            central_force_effective_potential(0.0)
        with self.assertRaises(ValueError):
            central_force_effective_potential(1.0, exponent=0.0)
        with self.assertRaises(ValueError):
            central_force_effective_potential(1.0, k=-1.0)
        with self.assertRaises(ValueError):
            central_force_turning_points(exponent=2.5)
        with self.assertRaises(ValueError):
            central_force_effective_potential_curve(1)
        with self.assertRaises(ValueError):
            central_force_effective_potential_curve(10, r_min_m=2.0, r_max_m=1.0)
        with self.assertRaises(ValueError):
            central_force_effective_potential(math.nan)


if __name__ == "__main__":
    unittest.main()
