"""Unit tests for ssislib.math_trees_reference (stdlib-only, full branch coverage)."""

import itertools
import math
import unittest

from ssislib.math_trees_reference import (
    DEFAULT_ODD_HARMONICS,
    MATH_TREE_TOPICS,
    PRISM_SPECTRAL_BANDS,
    RIEMANN_FIRST_TEN_ZEROS,
    critical_angle,
    euler_helix_metrics,
    euler_helix_point,
    euler_unit_phase,
    fourier_epicycle_chain,
    fourier_epicycle_trajectory,
    fourier_odd_square_coefficients,
    gaussian_bell,
    gaussian_fwhm,
    gaussian_multitier_value,
    gaussian_pdf,
    lissajous_closed_curve_info,
    lissajous_point,
    lissajous_self_intersections_count,
    math_tree_entry,
    prism_deviation_angle,
    prism_minimum_deviation,
    prism_spectral_dispersion,
    riemann_zero_residual,
    riemann_zeta_critical_line,
    snell_refraction_angle,
)


class NewtonPrismTests(unittest.TestCase):
    def test_snell_positive_negative_and_zero_angles(self):
        self.assertEqual(snell_refraction_angle(0.0, 1.0, 1.5), 0.0)
        theta1 = math.radians(30.0)
        theta2 = snell_refraction_angle(theta1, 1.0, 1.5)
        self.assertAlmostEqual(1.0 * math.sin(theta1), 1.5 * math.sin(theta2), places=15)
        # Odd symmetry for negative incidence angle.
        self.assertAlmostEqual(snell_refraction_angle(-theta1, 1.0, 1.5), -theta2, places=15)

    def test_snell_grazing_and_total_internal_reflection(self):
        # Grazing incidence from air into glass gives critical angle.
        theta_c = critical_angle(1.5, 1.0)
        self.assertAlmostEqual(snell_refraction_angle(0.5 * math.pi, 1.0, 1.5), theta_c, places=15)
        self.assertAlmostEqual(snell_refraction_angle(-0.5 * math.pi, 1.0, 1.5), -theta_c, places=15)
        # Grazing incidence in identical media hits exact sine == 1 boundary.
        self.assertAlmostEqual(snell_refraction_angle(0.5 * math.pi, 1.5, 1.5), 0.5 * math.pi, places=15)
        self.assertAlmostEqual(snell_refraction_angle(-0.5 * math.pi, 1.5, 1.5), -0.5 * math.pi, places=15)
        # Grazing incidence from denser into rarer medium triggers TIR.
        with self.assertRaises(ValueError):
            snell_refraction_angle(0.5 * math.pi, 1.5, 1.0)
        # Out-of-range incidence angle.
        with self.assertRaises(ValueError):
            snell_refraction_angle(0.5 * math.pi + 0.01, 1.0, 1.5)
        # Non-positive refractive index / invalid critical angle.
        with self.assertRaises(ValueError):
            snell_refraction_angle(0.2, 0.0, 1.5)
        with self.assertRaises(ValueError):
            critical_angle(1.0, 1.5)

    def test_prism_deviation_and_minimum_deviation(self):
        apex = math.radians(60.0)
        n = 1.5
        delta_min = prism_minimum_deviation(apex, n)
        # At minimum deviation, theta1 = asin(n * sin(A / 2)).
        theta1_sym = math.asin(n * math.sin(0.5 * apex))
        self.assertAlmostEqual(prism_deviation_angle(theta1_sym, apex, n), delta_min, places=14)
        # Off-symmetric incidence gives strictly greater deviation.
        self.assertGreater(prism_deviation_angle(theta1_sym + 0.15, apex, n), delta_min)
        self.assertGreater(prism_deviation_angle(theta1_sym - 0.15, apex, n), delta_min)
        # Invalid apex angles.
        with self.assertRaises(ValueError):
            prism_minimum_deviation(0.0, n)
        with self.assertRaises(ValueError):
            prism_minimum_deviation(math.pi, n)
        # Unreachable minimum deviation (TIR inside prism).
        with self.assertRaises(ValueError):
            prism_minimum_deviation(math.radians(90.0), 1.5)
        # TIR at exit face for shallow incidence.
        with self.assertRaises(ValueError):
            prism_deviation_angle(0.0, math.radians(60.0), 1.5)

    def test_prism_spectral_dispersion_ordering_and_validation(self):
        self.assertEqual(len(PRISM_SPECTRAL_BANDS), 6)
        names = [b[0] for b in PRISM_SPECTRAL_BANDS]
        self.assertEqual(names, ["red", "orange", "yellow", "green", "blue", "violet"])
        indices = [b[2] for b in PRISM_SPECTRAL_BANDS]
        self.assertEqual(indices, sorted(indices))

        result = prism_spectral_dispersion(math.radians(48.0), math.radians(60.0))
        devs = [entry["deviation_rad"] for entry in result["bands"]]
        for earlier, later in itertools.pairwise(devs):
            self.assertLess(earlier, later)
        self.assertAlmostEqual(
            result["angular_spread_rad"],
            result["deviations_rad"]["violet"] - result["deviations_rad"]["red"],
            places=15,
        )
        # Validation errors.
        with self.assertRaises(ValueError):
            prism_spectral_dispersion(0.8, 1.0, bands=())
        with self.assertRaises(ValueError):
            prism_spectral_dispersion(0.8, 1.0, bands=(("red", 650.0),))
        with self.assertRaises(ValueError):
            prism_spectral_dispersion(0.8, 1.0, bands=(("", 650.0, 1.5),))


class EulerHelixTests(unittest.TestCase):
    def test_euler_unit_phase_identities(self):
        self.assertAlmostEqual(euler_unit_phase(0.0), 1.0 + 0j, places=15)
        self.assertAlmostEqual(euler_unit_phase(math.pi), -1.0 + 0j, places=15)
        self.assertAlmostEqual(euler_unit_phase(0.5 * math.pi), 1j, places=15)
        z = euler_unit_phase(1.234)
        self.assertAlmostEqual(abs(z), 1.0, places=15)

    def test_euler_helix_point_and_taper_clamp(self):
        p = euler_helix_point(0.5 * math.pi, radius=2.0, pitch_per_radian=0.5)
        self.assertAlmostEqual(p[0], 0.0, places=15)
        self.assertAlmostEqual(p[1], 2.0, places=15)
        self.assertAlmostEqual(p[2], 0.25 * math.pi, places=15)
        # Conical taper clamps radius at zero.
        tip = euler_helix_point(10.0, radius=1.0, pitch_per_radian=0.5, taper_rate=0.2)
        self.assertEqual(tip[0], 0.0)
        self.assertEqual(tip[1], 0.0)
        self.assertAlmostEqual(tip[2], 5.0, places=15)

    def test_euler_helix_metrics(self):
        metrics = euler_helix_metrics(3.0, 4.0)
        self.assertAlmostEqual(metrics["arc_length_rate"], 5.0, places=15)
        self.assertAlmostEqual(metrics["curvature"], 3.0 / 25.0, places=15)
        self.assertAlmostEqual(metrics["torsion"], 4.0 / 25.0, places=15)
        with self.assertRaises(ValueError):
            euler_helix_metrics(0.0, 0.0)


class GaussTests(unittest.TestCase):
    def test_gaussian_bell_fwhm_and_pdf_normalization(self):
        sigma = 0.150
        self.assertAlmostEqual(gaussian_bell(0.0, sigma=sigma), 1.0, places=15)
        half_width = 0.5 * gaussian_fwhm(sigma)
        self.assertAlmostEqual(gaussian_bell(half_width, sigma=sigma), 0.5, places=15)
        self.assertAlmostEqual(gaussian_bell(-half_width, sigma=sigma), 0.5, places=15)
        # Numerical midpoint integration over [-8 sigma, 8 sigma] gives ~1.0.
        steps = 400
        span = 8.0 * sigma
        dx = (2.0 * span) / steps
        integral = sum(gaussian_pdf(-span + (i + 0.5) * dx, sigma=sigma) for i in range(steps)) * dx
        self.assertAlmostEqual(integral, 1.0, places=12)

    def test_gaussian_multitier_superposition_and_validation(self):
        tiers = ((1.0, 0.0, 0.150), (0.5, 0.3, 0.2))
        expected = gaussian_bell(0.1, sigma=0.150, center=0.0) + 0.5 * gaussian_bell(0.1, sigma=0.2, center=0.3)
        self.assertAlmostEqual(gaussian_multitier_value(0.1, tiers), expected, places=15)
        with self.assertRaises(ValueError):
            gaussian_multitier_value(0.0, ())
        with self.assertRaises(ValueError):
            gaussian_multitier_value(0.0, ((1.0, 0.0),))


class FourierEpicycleTests(unittest.TestCase):
    def test_odd_square_coefficients_and_validation(self):
        self.assertEqual(DEFAULT_ODD_HARMONICS, (1, 3, 5, 7, 9))
        coeffs = fourier_odd_square_coefficients()
        self.assertEqual([k for k, _ in coeffs], [1, 3, 5, 7, 9])
        for k, c in coeffs:
            self.assertAlmostEqual(c, 4.0 / (math.pi * k), places=15)
        scaled = fourier_odd_square_coefficients((1, 3), amplitude=2.0)
        self.assertAlmostEqual(scaled[0][1], 8.0 / math.pi, places=15)
        with self.assertRaises(ValueError):
            fourier_odd_square_coefficients(())
        with self.assertRaises(ValueError):
            fourier_odd_square_coefficients((1, 2, 3))
        with self.assertRaises(ValueError):
            fourier_odd_square_coefficients((0,))

    def test_epicycle_chain_continuity_and_trajectory(self):
        harmonics = ((1, 1.0), (3, 0.5j), (-2, 0.25))
        t = 0.7
        result = fourier_epicycle_chain(t, harmonics)
        chain = result["chain"]
        self.assertEqual(len(chain), 3)
        self.assertEqual(chain[0]["center"], 0j)
        for prev, curr in itertools.pairwise(chain):
            self.assertEqual(prev["tip"], curr["center"])
        self.assertEqual(chain[-1]["tip"], result["point"])
        for link, (k, coeff) in zip(chain, harmonics):
            self.assertEqual(link["harmonic"], k)
            self.assertAlmostEqual(link["radius"], abs(coeff), places=15)
        expected = sum(complex(c) * complex(math.cos(k * t), math.sin(k * t)) for k, c in harmonics)
        self.assertAlmostEqual(result["point"], expected, places=14)

        traj = fourier_epicycle_trajectory(harmonics, 16)
        self.assertEqual(len(traj), 16)
        self.assertAlmostEqual(traj[0], sum(complex(c) for _, c in harmonics), places=14)
        self.assertAlmostEqual(traj[8], fourier_epicycle_chain(math.pi, harmonics)["point"], places=14)

        with self.assertRaises(ValueError):
            fourier_epicycle_chain(0.0, ())
        with self.assertRaises(ValueError):
            fourier_epicycle_chain(0.0, ((1,),))
        with self.assertRaises(ValueError):
            fourier_epicycle_chain(0.0, ((1.5, 1.0),))
        with self.assertRaises(ValueError):
            fourier_epicycle_chain(0.0, ((1, float("nan")),))
        with self.assertRaises(ValueError):
            fourier_epicycle_trajectory(harmonics, 1)


class RiemannZetaTests(unittest.TestCase):
    def test_critical_line_at_zero_imaginary_part(self):
        value = riemann_zeta_critical_line(0.0, terms=64)
        self.assertAlmostEqual(value.real, -1.4603545088095868, places=12)
        self.assertAlmostEqual(value.imag, 0.0, places=14)

    def test_first_ten_nontrivial_zeros_residuals(self):
        self.assertEqual(len(RIEMANN_FIRST_TEN_ZEROS), 10)
        for index in range(1, 11):
            gamma, value, residual = riemann_zero_residual(index, terms=64)
            self.assertEqual(gamma, RIEMANN_FIRST_TEN_ZEROS[index - 1])
            self.assertEqual(residual, abs(value))
            self.assertLess(residual, 1e-9, msg=f"zero #{index} residual too large: {residual}")

    def test_riemann_validation(self):
        with self.assertRaises(ValueError):
            riemann_zero_residual(0)
        with self.assertRaises(ValueError):
            riemann_zero_residual(11)
        with self.assertRaises(ValueError):
            riemann_zeta_critical_line(14.1, terms=0)


class LissajousTests(unittest.TestCase):
    def test_point_periodicity_and_closed_curve_info(self):
        self.assertAlmostEqual(lissajous_point(0.0, 3, 2, 0.5 * math.pi)[0], 1.0, places=15)
        self.assertAlmostEqual(lissajous_point(0.0, 3, 2, 0.5 * math.pi)[1], 0.0, places=15)

        info_3_2 = lissajous_closed_curve_info(3, 2, 0.0)
        self.assertTrue(info_3_2["is_closed"])
        self.assertEqual(info_3_2["ratio"], (3, 2))
        self.assertAlmostEqual(info_3_2["period"], 2.0 * math.pi, places=15)
        self.assertFalse(info_3_2["is_degenerate"])
        self.assertEqual(info_3_2["self_intersections"], 7)
        self.assertEqual(info_3_2["x_zero_crossings"], 6)
        self.assertEqual(info_3_2["y_zero_crossings"], 4)

        # Common factor reduces cleanly.
        info_6_4 = lissajous_closed_curve_info(6, 4, 0.0)
        self.assertEqual(info_6_4["ratio"], (3, 2))
        self.assertAlmostEqual(info_6_4["period"], math.pi, places=15)

        # Rational float frequencies close cleanly.
        info_frac = lissajous_closed_curve_info(1.5, 1.0, 0.3)
        self.assertTrue(info_frac["is_closed"])
        self.assertEqual(info_frac["ratio"], (3, 2))
        self.assertAlmostEqual(info_frac["period"], 4.0 * math.pi, places=15)

        # Irrational ratio is not closed.
        info_irr = lissajous_closed_curve_info(math.sqrt(2.0), 1.0, 0.0)
        self.assertFalse(info_irr["is_closed"])
        self.assertIsNone(info_irr["ratio"])
        self.assertIsNone(info_irr["period"])
        self.assertIsNone(info_irr["self_intersections"])

    def test_self_intersections_numeric_verification(self):
        # Verify exact double-point count for non-degenerate 3:2 and 7:5 curves.
        for p, q, delta in ((3, 2, 0.3), (5, 4, 0.0), (7, 5, 0.3)):
            pts = set()
            for k in range(1, p):
                for m in range(2 * q):
                    t1 = 0.5 * ((2 * m + 1) * math.pi / q + 2 * math.pi * k / p)
                    pts.add((round(math.sin(p * t1 + delta), 7), round(math.sin(q * t1), 7)))
            for m in range(1, q):
                for k in range(2 * p):
                    t1 = 0.5 * (((2 * k + 1) * math.pi - 2 * delta) / p + 2 * math.pi * m / q)
                    pts.add((round(math.sin(p * t1 + delta), 7), round(math.sin(q * t1), 7)))
            self.assertEqual(lissajous_self_intersections_count(p, q, delta), len(pts))

        # Degenerate 2-to-1 retraced curves: (p-1)*(q-1)//2 crossings.
        self.assertEqual(lissajous_self_intersections_count(3, 2, 0.25 * math.pi), 1)
        self.assertEqual(lissajous_self_intersections_count(7, 5, 0.0), 12)
        self.assertEqual(lissajous_self_intersections_count(2, 1, 0.5 * math.pi), 0)
        self.assertEqual(lissajous_self_intersections_count(3, 1, 0.0), 0)

        with self.assertRaises(ValueError):
            lissajous_self_intersections_count(6, 4, 0.0)


class CatalogTests(unittest.TestCase):
    def test_catalog_contains_all_six_topics_and_lookup(self):
        expected = ("NEWTON", "EULER", "GAUSS", "FOURIER", "RIEMANN", "LISSAJOUS")
        self.assertEqual(tuple(MATH_TREE_TOPICS.keys()), expected)
        for name in expected:
            entry = math_tree_entry(name.lower())
            self.assertEqual(entry, MATH_TREE_TOPICS[name])
            self.assertIsNot(entry, MATH_TREE_TOPICS[name])
        with self.assertRaises(ValueError):
            math_tree_entry(123)  # type: ignore[arg-type]
        with self.assertRaises(KeyError):
            math_tree_entry("UNKNOWN")


if __name__ == "__main__":
    unittest.main()
