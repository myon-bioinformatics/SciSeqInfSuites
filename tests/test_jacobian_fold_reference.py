"""Scientific acceptance of the 2D continuum deformation and Jacobian fold closed forms."""

import math
import unittest

from ssislib import jacobian_fold_reference as jf
from ssislib.jacobian_fold_reference import (
    REPRESENTATIVE_POINTS,
    SOURCE_LINE,
    area_ratio,
    caustic_point,
    caustic_residual,
    deformation_gradient,
    fold_curve_y,
    green_lagrange_strain,
    horizontal_line_image_u,
    jacobian_determinant,
    jacobian_fold_facts,
    jacobian_fold_state,
    map_point,
    on_horizontal_line_image,
    orientation_sign,
    principal_stretches,
    right_cauchy_green,
    vertical_line_image_v,
)

GRID = [-3.0, -1.5, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
BAD = (float("nan"), float("inf"), float("-inf"), True, "1", None, 10**400)


def matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)) for i in range(2))


def transpose(a):
    return ((a[0][0], a[1][0]), (a[0][1], a[1][1]))


class JacobianFoldReferenceTests(unittest.TestCase):
    def test_representative_points_from_the_short(self):
        expected_sign = {1.0: 1, 7.0: 1, 0.0: 0, 6.0: 1, 3.5: 1, -2.5: -1}
        for x, y, u, v, det in REPRESENTATIVE_POINTS:
            with self.subTest(point=(x, y)):
                self.assertEqual(map_point(x, y), (u, v))
                self.assertEqual(jacobian_determinant(x, y), det)
                self.assertEqual(area_ratio(x, y), abs(det))
                self.assertEqual(orientation_sign(x, y), expected_sign[det])
        self.assertEqual(len(REPRESENTATIVE_POINTS), 6)

    def test_deformation_gradient_is_the_jacobian_by_central_differences(self):
        h = 1e-6
        for x in GRID:
            for y in GRID:
                f = deformation_gradient(x, y)
                du_dx = (map_point(x + h, y)[0] - map_point(x - h, y)[0]) / (2 * h)
                du_dy = (map_point(x, y + h)[0] - map_point(x, y - h)[0]) / (2 * h)
                dv_dx = (map_point(x + h, y)[1] - map_point(x - h, y)[1]) / (2 * h)
                dv_dy = (map_point(x, y + h)[1] - map_point(x, y - h)[1]) / (2 * h)
                for got, want in ((f[0][0], du_dx), (f[0][1], du_dy), (f[1][0], dv_dx), (f[1][1], dv_dy)):
                    self.assertAlmostEqual(got, want, places=7)
                self.assertEqual(f, ((2.0 * x, 1.0), (y, x)))
                self.assertAlmostEqual(f[0][0] * f[1][1] - f[0][1] * f[1][0], jacobian_determinant(x, y), places=12)

    def test_boundaries_and_origin(self):
        self.assertEqual(map_point(0.0, 0.0), (0.0, 0.0))
        self.assertEqual(deformation_gradient(0.0, 0.0), ((0.0, 1.0), (0.0, 0.0)))
        self.assertEqual(jacobian_determinant(0.0, 0.0), 0.0)
        self.assertEqual(orientation_sign(0.0, 0.0), 0)
        self.assertEqual(principal_stretches(0.0, 0.0), (1.0, 0.0))
        # x = 0: det F = -y, flipped above the origin and preserved below it.
        self.assertEqual(jacobian_determinant(0.0, 3.0), -3.0)
        self.assertEqual(orientation_sign(0.0, 3.0), -1)
        self.assertEqual(orientation_sign(0.0, -3.0), 1)
        self.assertEqual(map_point(0.0, 3.0), (3.0, 0.0))
        # y = 0: det F = 2x^2 >= 0, singular only at the origin.
        self.assertEqual(jacobian_determinant(2.0, 0.0), 8.0)
        self.assertEqual(jacobian_determinant(-2.0, 0.0), 8.0)
        self.assertEqual(map_point(-2.0, 0.0), (4.0, 0.0))
        self.assertEqual(orientation_sign(-2.0, 0.0), 1)
        # Integer inputs are accepted and converted.
        self.assertEqual(map_point(2, 1), (5.0, 2.0))

    def test_fold_curve_is_singular_and_separates_the_regions(self):
        for x in GRID:
            y = fold_curve_y(x)
            self.assertEqual(y, 2.0 * x * x)
            self.assertEqual(jacobian_determinant(x, y), 0.0)
            self.assertEqual(area_ratio(x, y), 0.0)
            self.assertEqual(orientation_sign(x, y), 0)
            self.assertEqual(orientation_sign(x, y - 0.5), 1)
            self.assertEqual(orientation_sign(x, y + 0.5), -1)
            self.assertEqual(jacobian_fold_state(x, y)["region"], "fold")
            self.assertEqual(jacobian_fold_state(x, y - 0.5)["region"], "preserved")
            self.assertEqual(jacobian_fold_state(x, y + 0.5)["region"], "flipped")

    def test_caustic_is_the_fold_image_and_satisfies_4u3_equals_27v2(self):
        for x in GRID:
            u, v = caustic_point(x)
            self.assertEqual((u, v), (3.0 * x * x, 2.0 * x**3))
            self.assertEqual(map_point(x, fold_curve_y(x)), (u, v))
            self.assertEqual(caustic_residual(u, v), 0.0)
            self.assertEqual(4.0 * u**3, 27.0 * v * v)
        self.assertEqual(caustic_point(1.0), (3.0, 2.0))
        self.assertEqual(caustic_point(-1.0), (3.0, -2.0))
        self.assertEqual(caustic_point(0.0), (0.0, 0.0))
        self.assertNotEqual(caustic_residual(3.25, 1.5), 0.0)
        self.assertGreater(caustic_residual(4.0, 0.0), 0.0)
        self.assertLess(caustic_residual(0.0, 1.0), 0.0)

    def test_horizontal_line_images_are_parabolas(self):
        for y in GRID:
            if y == 0.0:
                continue
            for x in GRID:
                u, v = map_point(x, y)
                self.assertAlmostEqual(horizontal_line_image_u(v, y), u, places=12)
                self.assertTrue(on_horizontal_line_image(u, v, y))
                self.assertFalse(on_horizontal_line_image(u + 1.0, v, y))
        self.assertEqual(horizontal_line_image_u(2.0, 1.0), 5.0)
        self.assertEqual(horizontal_line_image_u(1.5, -1.0), 1.25)

    def test_horizontal_axis_maps_to_the_degenerate_ray(self):
        for x in GRID:
            u, v = map_point(x, 0.0)
            self.assertEqual(v, 0.0)
            self.assertGreaterEqual(u, 0.0)
            self.assertTrue(on_horizontal_line_image(u, v, 0.0))
        self.assertTrue(on_horizontal_line_image(0.0, 0.0, 0.0))
        self.assertTrue(on_horizontal_line_image(0.0, -0.0, 0.0))
        self.assertFalse(on_horizontal_line_image(-1.0, 0.0, 0.0))
        self.assertFalse(on_horizontal_line_image(1.0, 0.5, 0.0))
        self.assertFalse(on_horizontal_line_image(1.0, -0.5, 0.0))
        with self.assertRaises(ValueError):
            horizontal_line_image_u(0.0, 0.0)
        with self.assertRaises(ValueError):
            horizontal_line_image_u(1.0, -0.0)

    def test_vertical_line_images_are_straight_lines(self):
        for x in GRID:
            for y in GRID:
                u, v = map_point(x, y)
                self.assertAlmostEqual(vertical_line_image_v(u, x), v, places=12)
        # x = 0: the vertical axis maps onto v = 0.
        for y in GRID:
            u, v = map_point(0.0, y)
            self.assertEqual(vertical_line_image_v(u, 0.0), 0.0)
            self.assertEqual(v, 0.0)
        self.assertEqual(vertical_line_image_v(5.0, 2.0), 2.0)

    def test_right_cauchy_green_equals_f_transpose_f(self):
        for x in GRID:
            for y in GRID:
                f = deformation_gradient(x, y)
                c = right_cauchy_green(x, y)
                expected = matmul(transpose(f), f)
                for i in range(2):
                    for j in range(2):
                        self.assertAlmostEqual(c[i][j], expected[i][j], places=12)
                self.assertEqual(c[0][1], c[1][0])
                det_c = c[0][0] * c[1][1] - c[0][1] * c[1][0]
                self.assertAlmostEqual(det_c, jacobian_determinant(x, y) ** 2, places=9)
        self.assertEqual(right_cauchy_green(1.0, 1.0), ((5.0, 3.0), (3.0, 2.0)))
        self.assertEqual(right_cauchy_green(0.0, 0.0), ((0.0, 0.0), (0.0, 1.0)))

    def test_principal_stretch_identities(self):
        for x in GRID:
            for y in GRID + [fold_curve_y(g) for g in GRID]:
                sigma1, sigma2 = principal_stretches(x, y)
                c = right_cauchy_green(x, y)
                self.assertGreaterEqual(sigma1, sigma2)
                self.assertGreaterEqual(sigma2, 0.0)
                self.assertAlmostEqual(sigma1 * sigma2, area_ratio(x, y), places=12)
                self.assertAlmostEqual(sigma1 * sigma1 + sigma2 * sigma2, c[0][0] + c[1][1], places=10)
                # Each sigma^2 is an eigenvalue of C.
                for s in (sigma1, sigma2):
                    lam = s * s
                    det = (c[0][0] - lam) * (c[1][1] - lam) - c[0][1] * c[1][0]
                    self.assertAlmostEqual(det, 0.0, places=9)

    def test_principal_stretches_on_the_fold_and_known_values(self):
        for x in GRID:
            sigma1, sigma2 = principal_stretches(x, fold_curve_y(x))
            self.assertEqual(sigma2, 0.0)
            c = right_cauchy_green(x, fold_curve_y(x))
            self.assertAlmostEqual(sigma1, math.sqrt(c[0][0] + c[1][1]), places=12)
        sigma1, sigma2 = principal_stretches(1.0, 1.0)
        self.assertAlmostEqual(sigma1, (1.0 + math.sqrt(5.0)) / 2.0 + 1.0, places=12)
        self.assertAlmostEqual(sigma1 * sigma2, 1.0, places=12)

    def test_principal_stretches_near_equal_stretch_points(self):
        # Regression: trace - 2 |det F| cancels to a small negative value near (0, -1).
        cases = (
            (-8.795166933467607e-09, -1.0000000092052224),
            (7.500000000000001e-09, -1.0),
            (-7.500000000000001e-09, -1.0),
            # Symmetric neighbourhood of (0, +1).
            (8.795166933467607e-09, 1.0000000092052224),
            (-8.795166933467607e-09, 1.0000000092052224),
            (7.500000000000001e-09, 1.0),
            (-7.500000000000001e-09, 1.0),
            (0.0, -1.0),
            (0.0, 1.0),
            (1e-12, -1.0),
            (1e-12, 1.0),
        )
        for x, y in cases:
            with self.subTest(point=(x, y)):
                sigma1, sigma2 = principal_stretches(x, y)
                self.assertTrue(math.isfinite(sigma1) and math.isfinite(sigma2))
                self.assertGreaterEqual(sigma1, 1.0)
                self.assertGreaterEqual(sigma1, sigma2)
                self.assertGreater(sigma2, 0.0)
                self.assertAlmostEqual(sigma1, 1.0, places=6)
                self.assertAlmostEqual(sigma2, 1.0, places=6)
                self.assertAlmostEqual(sigma1 * sigma2, area_ratio(x, y), places=12)
                # Closed form: sigma1 = (hypot(3x, y - 1) + hypot(x, y + 1)) / 2.
                expected = 0.5 * (math.hypot(3.0 * x, y - 1.0) + math.hypot(x, y + 1.0))
                self.assertEqual(sigma1, expected)
        self.assertEqual(principal_stretches(0.0, -1.0), (1.0, 1.0))
        self.assertEqual(principal_stretches(0.0, 1.0), (1.0, 1.0))

    def test_principal_stretches_match_cauchy_green_eigenvalues_randomly(self):
        import random

        rng = random.Random(380)
        for _ in range(2000):
            x = rng.uniform(-5.0, 5.0)
            y = rng.choice((rng.uniform(-5.0, 5.0), -1.0, 1.0, 2.0 * x * x)) + rng.uniform(-1e-8, 1e-8)
            sigma1, sigma2 = principal_stretches(x, y)
            c = right_cauchy_green(x, y)
            trace = c[0][0] + c[1][1]
            det_c = c[0][0] * c[1][1] - c[0][1] * c[1][0]
            disc = math.sqrt(max(trace * trace - 4.0 * det_c, 0.0))
            self.assertAlmostEqual(sigma1, math.sqrt(0.5 * (trace + disc)), places=9)
            self.assertGreaterEqual(sigma1, 1.0)
            self.assertAlmostEqual(sigma1 * sigma2, area_ratio(x, y), places=12)

    def test_green_lagrange_strain(self):
        for x in GRID:
            for y in GRID:
                c = right_cauchy_green(x, y)
                e = green_lagrange_strain(x, y)
                self.assertEqual(e[0][0], 0.5 * (c[0][0] - 1.0))
                self.assertEqual(e[1][1], 0.5 * (c[1][1] - 1.0))
                self.assertEqual(e[0][1], 0.5 * c[0][1])
                self.assertEqual(e[1][0], e[0][1])
        self.assertEqual(green_lagrange_strain(1.0, 1.0), ((2.0, 1.5), (1.5, 0.5)))
        # The origin is not an identity deformation: E = (C - I) / 2 with C = diag(0, 1).
        self.assertEqual(green_lagrange_strain(0.0, 0.0), ((-0.5, 0.0), (0.0, 0.0)))

    def test_state_and_facts(self):
        state = jacobian_fold_state(0.5, 3.0)
        self.assertEqual(state["image"], (3.25, 1.5))
        self.assertEqual(state["jacobian_determinant"], -2.5)
        self.assertEqual(state["area_ratio"], 2.5)
        self.assertEqual(state["orientation_sign"], -1)
        self.assertEqual(state["region"], "flipped")
        self.assertEqual(state["deformation_gradient"], ((1.0, 1.0), (3.0, 0.5)))
        self.assertEqual(state["principal_stretches"], principal_stretches(0.5, 3.0))
        self.assertEqual(state["green_lagrange_strain"], green_lagrange_strain(0.5, 3.0))
        self.assertEqual(state["right_cauchy_green"], right_cauchy_green(0.5, 3.0))
        self.assertEqual((state["x"], state["y"]), (0.5, 3.0))
        facts = jacobian_fold_facts()
        self.assertEqual(facts["source"], SOURCE_LINE)
        self.assertEqual(SOURCE_LINE, "https://x.com/matheorems/status/2136165015539593306")
        self.assertEqual(facts["representative_points"], REPRESENTATIVE_POINTS)
        self.assertEqual(facts["fold_curve"], "y = 2x^2")
        for name in jf.__all__:
            self.assertTrue(hasattr(jf, name), name)

    def test_invalid_inputs_rejected(self):
        two_arg = (
            map_point,
            deformation_gradient,
            jacobian_determinant,
            area_ratio,
            orientation_sign,
            right_cauchy_green,
            principal_stretches,
            green_lagrange_strain,
            jacobian_fold_state,
            horizontal_line_image_u,
            vertical_line_image_v,
            caustic_residual,
        )
        for func in two_arg:
            for bad in BAD:
                with self.subTest(func=func.__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        func(bad, 1.0)
                    with self.assertRaises(ValueError):
                        func(1.0, bad)
        for func in (fold_curve_y, caustic_point):
            for bad in BAD:
                with self.subTest(func=func.__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        func(bad)
        for bad in BAD:
            with self.assertRaises(ValueError):
                on_horizontal_line_image(bad, 0.0, 1.0)
            with self.assertRaises(ValueError):
                on_horizontal_line_image(0.0, bad, 1.0)
            with self.assertRaises(ValueError):
                on_horizontal_line_image(0.0, 0.0, bad)

    def test_nonfinite_results_rejected(self):
        big = 1e200
        with self.assertRaises(ValueError):
            deformation_gradient(1e308, 1.0)
        for func in (
            map_point,
            jacobian_determinant,
            area_ratio,
            orientation_sign,
            right_cauchy_green,
            principal_stretches,
            green_lagrange_strain,
            jacobian_fold_state,
        ):
            with self.subTest(func=func.__name__):
                with self.assertRaises(ValueError):
                    func(big, big)
        for func in (fold_curve_y, caustic_point):
            with self.assertRaises(ValueError):
                func(big)
        with self.assertRaises(ValueError):
            caustic_residual(big, 0.0)
        with self.assertRaises(ValueError):
            caustic_residual(0.0, big)
        with self.assertRaises(ValueError):
            vertical_line_image_v(big, big)
        with self.assertRaises(ValueError):
            horizontal_line_image_u(big, 1e-200)
        with self.assertRaises(ValueError):
            on_horizontal_line_image(0.0, big, 1e-200)
        # Overflow of x * y alone, while x^2 + y stays finite.
        with self.assertRaises(ValueError):
            map_point(1e300, 1e300)


if __name__ == "__main__":
    unittest.main()
