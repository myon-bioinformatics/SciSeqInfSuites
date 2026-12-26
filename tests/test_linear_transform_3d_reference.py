"""Scientific acceptance of the 3D linear-transform continuum-mechanics reference."""

import dataclasses
import math
import unittest
from unittest import mock

import ssislib.linear_transform_3d_reference as ref
from ssislib.linear_transform_3d_reference import (
    CLASS_IMPROPER_ORTHOGONAL,
    CLASS_INVERTIBLE,
    CLASS_ISOCHORIC,
    CLASS_RANK_0,
    CLASS_RANK_1,
    CLASS_RANK_2,
    CLASS_ROTATION,
    IDENTITY_3,
    SOURCE_URL,
    TRANSFORM_3D_PRESETS,
    DeformationState3D,
    apply_transform,
    as_matrix3,
    deformation_state_3d,
    depth_shear_matrix,
    determinant,
    green_lagrange_strain,
    is_diagonal,
    is_orthogonal,
    isochoric_stretch_matrix,
    line_projection_matrix,
    matmul,
    matrix_group,
    matrix_rank,
    orientation,
    pitch_matrix,
    plane_projection_matrix,
    preset_by_name,
    principal_invariants,
    principal_stretch_method,
    principal_stretches,
    right_cauchy_green,
    roll_matrix,
    signed_volume_ratio,
    simple_shear_matrix,
    simple_shear_parameter,
    simple_shear_principal_stretches,
    transpose,
    uniform_scale_matrix,
    x_reflection_matrix,
    y_reflection_matrix,
    yaw_matrix,
)

ZERO_3 = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _close_matrix(case, a, b, places=12):
    for i in range(3):
        for j in range(3):
            case.assertAlmostEqual(a[i][j], b[i][j], places=places)


class ConstructorTests(unittest.TestCase):
    def test_source_url(self):
        self.assertEqual(
            SOURCE_URL, "https://x.com/mathelirium/status/2136819445154603510"
        )

    def test_yaw_matches_video_frame(self):
        # Video frame: A = [[0.61, 0, 0.80], [0, 1, 0], [-0.80, 0, 0.61]], det A = 1.
        m = yaw_matrix(math.atan2(0.80, 0.61))
        _close_matrix(
            self, m, ((0.61, 0.0, 0.80), (0.0, 1.0, 0.0), (-0.80, 0.0, 0.61)), places=2
        )
        self.assertAlmostEqual(determinant(m), 1.0, places=14)

    def test_roll_matches_video_frame(self):
        # Video frame: B = [[1, 0, 0], [0, 0.61, -0.80], [0, 0.80, 0.61]], det B = 1.
        m = roll_matrix(math.atan2(0.80, 0.61))
        _close_matrix(
            self, m, ((1.0, 0.0, 0.0), (0.0, 0.61, -0.80), (0.0, 0.80, 0.61)), places=2
        )
        self.assertAlmostEqual(determinant(m), 1.0, places=14)

    def test_pitch_matches_video_frame(self):
        # Video frame: A = [[0.98, -0.22, 0], [0.22, 0.98, 0], [0, 0, 1]], det A = 1.
        m = pitch_matrix(math.atan2(0.22, 0.98))
        _close_matrix(
            self, m, ((0.98, -0.22, 0.0), (0.22, 0.98, 0.0), (0.0, 0.0, 1.0)), places=2
        )

    def test_rotations_are_identity_at_zero_and_compose(self):
        for ctor in (yaw_matrix, roll_matrix, pitch_matrix):
            _close_matrix(self, ctor(0.0), IDENTITY_3)
            _close_matrix(self, matmul(ctor(0.7), ctor(-0.7)), IDENTITY_3)
            _close_matrix(self, matmul(ctor(0.3), ctor(0.4)), ctor(0.7))
            self.assertTrue(is_orthogonal(ctor(1.1)))

    def test_rotation_axes_are_fixed(self):
        self.assertEqual(
            apply_transform(yaw_matrix(0.9), (0.0, 2.0, 0.0)), (0.0, 2.0, 0.0)
        )
        self.assertEqual(
            apply_transform(roll_matrix(0.9), (2.0, 0.0, 0.0)), (2.0, 0.0, 0.0)
        )
        self.assertEqual(
            apply_transform(pitch_matrix(0.9), (0.0, 0.0, 2.0)), (0.0, 0.0, 2.0)
        )

    def test_yaw_quarter_turn(self):
        m = yaw_matrix(math.pi / 2.0)
        x, y, z = apply_transform(m, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(x, 0.0, places=15)
        self.assertEqual(y, 0.0)
        self.assertAlmostEqual(z, -1.0, places=15)

    def test_depth_shear_matches_video(self):
        self.assertEqual(
            depth_shear_matrix(0.44),
            ((1.0, 0.0, 0.44), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        self.assertEqual(depth_shear_matrix(-0.47)[0][2], -0.47)
        self.assertEqual(determinant(depth_shear_matrix(3.0)), 1.0)
        self.assertEqual(
            apply_transform(depth_shear_matrix(0.5), (0.0, 0.0, 2.0)), (1.0, 0.0, 2.0)
        )

    def test_simple_shear_positions(self):
        for row in range(3):
            for col in range(3):
                if row == col:
                    continue
                m = simple_shear_matrix(0.3, row, col)
                self.assertEqual(m[row][col], 0.3)
                self.assertAlmostEqual(determinant(m), 1.0, places=15)
                self.assertEqual(simple_shear_parameter(m), 0.3)
        self.assertEqual(simple_shear_matrix(0.44, 0, 2), depth_shear_matrix(0.44))

    def test_simple_shear_rejects_bad_positions(self):
        for row, col in ((0, 0), (1, 1), (2, 2)):
            with self.assertRaises(ValueError):
                simple_shear_matrix(0.1, row, col)
        for row, col in ((-1, 0), (0, 3), (0.0, 1), (0, True), ("0", 1)):
            with self.assertRaises(ValueError):
                simple_shear_matrix(0.1, row, col)

    def test_volume_fixed_matches_video(self):
        # Video frame: A = diag(1.19, 0.71, 1.19), det A = 1.00; 1/1.19**2 = 0.7062.
        m = isochoric_stretch_matrix(1.19)
        self.assertEqual(m[0][0], 1.19)
        self.assertAlmostEqual(m[1][1], 0.71, places=2)
        self.assertEqual(m[2][2], 1.19)
        self.assertAlmostEqual(determinant(m), 1.0, places=14)
        for s in (0.3, 0.87, 1.0, 1.25, 2.5):
            self.assertAlmostEqual(
                determinant(isochoric_stretch_matrix(s)), 1.0, places=13
            )

    def test_volume_fixed_rejects_nonpositive_and_extremes(self):
        for s in (0.0, -1.0):
            with self.assertRaises(ValueError):
                isochoric_stretch_matrix(s)
        with self.assertRaises(ValueError):
            isochoric_stretch_matrix(1e-200)
        with self.assertRaises(ValueError):
            isochoric_stretch_matrix(1e200)

    def test_uniform_scale_matches_video(self):
        # Video frame: B = diag(0.57, 0.57, 0.57), det B = 0.18 (0.57**3 = 0.185193).
        m = uniform_scale_matrix(0.57)
        self.assertEqual(m, ((0.57, 0.0, 0.0), (0.0, 0.57, 0.0), (0.0, 0.0, 0.57)))
        self.assertAlmostEqual(determinant(m), 0.57**3, places=15)
        self.assertLess(abs(determinant(m) - 0.18), 0.006)  # displayed as 0.18
        self.assertAlmostEqual(determinant(uniform_scale_matrix(-2.0)), -8.0, places=14)

    def test_reflections_match_video(self):
        # Video frames: A = diag(0.54, 1, 1) det 0.54, A = diag(-1, 1, 1) det -1,
        # B = diag(1, 0.54, 1) det 0.54.
        self.assertEqual(
            x_reflection_matrix(0.54),
            ((0.54, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        self.assertEqual(
            x_reflection_matrix(-1.0),
            ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        self.assertEqual(determinant(x_reflection_matrix(-1.0)), -1.0)
        self.assertEqual(
            y_reflection_matrix(0.54),
            ((1.0, 0.0, 0.0), (0.0, 0.54, 0.0), (0.0, 0.0, 1.0)),
        )
        self.assertEqual(determinant(y_reflection_matrix(0.54)), 0.54)
        self.assertEqual(
            apply_transform(x_reflection_matrix(-1.0), (1.0, 2.0, 3.0)),
            (-1.0, 2.0, 3.0),
        )
        self.assertEqual(
            apply_transform(y_reflection_matrix(-1.0), (1.0, 2.0, 3.0)),
            (1.0, -2.0, 3.0),
        )

    def test_projections_match_video(self):
        # Final frame: onto a plane A = diag(1, 1, 0); onto a line B = diag(1, 0, 0).
        self.assertEqual(
            plane_projection_matrix(0.0),
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
        )
        self.assertEqual(
            line_projection_matrix(0.0),
            ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        )
        self.assertEqual(plane_projection_matrix(0.77)[2][2], 0.77)
        self.assertEqual(line_projection_matrix(0.77)[1][1], 0.77)
        self.assertEqual(
            apply_transform(plane_projection_matrix(0.0), (1.0, 2.0, 3.0)),
            (1.0, 2.0, 0.0),
        )
        self.assertEqual(
            apply_transform(line_projection_matrix(0.0), (1.0, 2.0, 3.0)),
            (1.0, 0.0, 0.0),
        )


class ValidationTests(unittest.TestCase):
    def test_scalar_inputs_rejected(self):
        bad = (True, False, "1", None, math.nan, math.inf, -math.inf, 10**400, [1.0])
        ctors = (
            yaw_matrix,
            roll_matrix,
            pitch_matrix,
            depth_shear_matrix,
            isochoric_stretch_matrix,
            uniform_scale_matrix,
            x_reflection_matrix,
            y_reflection_matrix,
            plane_projection_matrix,
            line_projection_matrix,
            simple_shear_principal_stretches,
        )
        for ctor in ctors:
            for value in bad:
                with (
                    self.subTest(ctor=ctor.__name__, value=repr(value)),
                    self.assertRaises(ValueError),
                ):
                    ctor(value)
        with self.assertRaises(ValueError):
            simple_shear_matrix(math.nan, 0, 1)

    def test_matrix_validation(self):
        bad = (
            None,
            "abc",
            ((1, 0, 0), (0, 1, 0)),
            ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)),
            ((1, 0, 0), (0, 1), (0, 0, 1)),
            ((1, 0, 0), 5, (0, 0, 1)),
            ((1, 0, 0), (0, 1, 0), (0, 0, math.nan)),
            ((1, 0, 0), (0, 1, 0), (0, 0, True)),
        )
        for m in bad:
            with self.subTest(m=repr(m)), self.assertRaises(ValueError):
                as_matrix3(m)
        self.assertEqual(as_matrix3([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), IDENTITY_3)

    def test_vector_validation(self):
        for v in (None, (1, 2), (1, 2, 3, 4), (1, 2, math.inf), "xyz"):
            with self.assertRaises(ValueError):
                apply_transform(IDENTITY_3, v)
        self.assertEqual(apply_transform(IDENTITY_3, [1, 2, 3]), (1.0, 2.0, 3.0))

    def test_tolerance_validation(self):
        for tol in (-1e-3, 1.0, 2.0, math.nan, True):
            with self.assertRaises(ValueError):
                matrix_rank(IDENTITY_3, tol)
        self.assertEqual(matrix_rank(IDENTITY_3, 0.0), 3)

    def test_overflow_results_rejected(self):
        big = uniform_scale_matrix(1e200)
        with self.assertRaises(ValueError):
            determinant(big)
        with self.assertRaises(ValueError):
            right_cauchy_green(big)
        with self.assertRaises(ValueError):
            apply_transform(big, (1e200, 0.0, 0.0))
        with self.assertRaises(ValueError):
            principal_invariants(uniform_scale_matrix(1e100))
        with self.assertRaises(ValueError):
            simple_shear_principal_stretches(1e200)


class AlgebraTests(unittest.TestCase):
    def test_transpose_and_matmul(self):
        m = ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 10.0))
        self.assertEqual(
            transpose(m), ((1.0, 4.0, 7.0), (2.0, 5.0, 8.0), (3.0, 6.0, 10.0))
        )
        self.assertEqual(matmul(m, IDENTITY_3), m)
        self.assertEqual(transpose(transpose(m)), m)

    def test_determinant_known_values(self):
        self.assertEqual(determinant(IDENTITY_3), 1.0)
        self.assertEqual(
            determinant(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 10.0))), -3.0
        )
        self.assertEqual(signed_volume_ratio(uniform_scale_matrix(2.0)), 8.0)

    def test_rank_classes(self):
        self.assertEqual(matrix_rank(IDENTITY_3), 3)
        self.assertEqual(matrix_rank(plane_projection_matrix(0.0)), 2)
        self.assertEqual(matrix_rank(line_projection_matrix(0.0)), 1)
        self.assertEqual(matrix_rank(ZERO_3), 0)
        # Rank-2 with vanishing diagonal: swap-like collapse.
        self.assertEqual(
            matrix_rank(((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))), 2
        )
        # Rank-1 with a single off-diagonal entry.
        self.assertEqual(
            matrix_rank(((0.0, 0.0, 0.0), (0.0, 0.0, 2.0), (0.0, 0.0, 0.0))), 1
        )
        # Scale relative: tiny invertible matrix keeps rank 3.
        self.assertEqual(matrix_rank(uniform_scale_matrix(1e-12)), 3)

    def test_orientation(self):
        self.assertEqual(orientation(IDENTITY_3), "proper")
        self.assertEqual(orientation(x_reflection_matrix(-1.0)), "improper")
        self.assertEqual(orientation(uniform_scale_matrix(-0.5)), "improper")
        self.assertEqual(orientation(plane_projection_matrix(0.0)), "singular")
        self.assertEqual(orientation(ZERO_3), "singular")

    def test_matrix_group(self):
        self.assertEqual(matrix_group(yaw_matrix(0.4)), CLASS_ROTATION)
        self.assertEqual(matrix_group(IDENTITY_3), CLASS_ROTATION)
        self.assertEqual(
            matrix_group(x_reflection_matrix(-1.0)), CLASS_IMPROPER_ORTHOGONAL
        )
        self.assertEqual(CLASS_IMPROPER_ORTHOGONAL, "O(3)\\SO(3)")
        self.assertEqual(matrix_group(depth_shear_matrix(0.44)), CLASS_ISOCHORIC)
        self.assertEqual(matrix_group(isochoric_stretch_matrix(1.19)), CLASS_ISOCHORIC)
        self.assertEqual(matrix_group(uniform_scale_matrix(0.57)), CLASS_INVERTIBLE)
        self.assertEqual(
            matrix_group(uniform_scale_matrix(-1.0)), CLASS_IMPROPER_ORTHOGONAL
        )
        # det = -1 but not orthogonal: invertible, not SL(3).
        self.assertEqual(
            matrix_group(((1.0, 0.5, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))),
            CLASS_INVERTIBLE,
        )
        self.assertEqual(matrix_group(plane_projection_matrix(0.0)), CLASS_RANK_2)
        self.assertEqual(matrix_group(line_projection_matrix(0.0)), CLASS_RANK_1)
        self.assertEqual(matrix_group(ZERO_3), CLASS_RANK_0)

    def test_right_cauchy_green_and_strain(self):
        f = depth_shear_matrix(0.5)
        c = right_cauchy_green(f)
        self.assertEqual(c, ((1.0, 0.0, 0.5), (0.0, 1.0, 0.0), (0.5, 0.0, 1.25)))
        e = green_lagrange_strain(f)
        self.assertEqual(e, ((0.0, 0.0, 0.25), (0.0, 0.0, 0.0), (0.25, 0.0, 0.125)))
        _close_matrix(self, green_lagrange_strain(roll_matrix(1.3)), ZERO_3)
        c2 = right_cauchy_green(uniform_scale_matrix(3.0))
        self.assertEqual(c2, ((9.0, 0.0, 0.0), (0.0, 9.0, 0.0), (0.0, 0.0, 9.0)))
        self.assertEqual(green_lagrange_strain(uniform_scale_matrix(3.0))[0][0], 4.0)

    def test_principal_invariants(self):
        self.assertEqual(principal_invariants(IDENTITY_3), (3.0, 3.0, 1.0))
        s = 1.3
        f = isochoric_stretch_matrix(s)
        l1, l2, l3 = s * s, 1.0 / s**4, s * s
        i1, i2, i3 = principal_invariants(f)
        self.assertAlmostEqual(i1, l1 + l2 + l3, places=13)
        self.assertAlmostEqual(i2, l1 * l2 + l2 * l3 + l3 * l1, places=13)
        self.assertAlmostEqual(i3, 1.0, places=13)
        k = 0.8
        i1, i2, i3 = principal_invariants(depth_shear_matrix(k))
        self.assertAlmostEqual(i1, 3.0 + k * k, places=14)
        self.assertAlmostEqual(i2, 3.0 + k * k, places=14)
        self.assertAlmostEqual(i3, 1.0, places=14)

    def test_is_diagonal_and_orthogonal(self):
        self.assertTrue(is_diagonal(uniform_scale_matrix(2.0)))
        self.assertFalse(is_diagonal(depth_shear_matrix(0.2)))
        self.assertTrue(is_orthogonal(pitch_matrix(2.0)))
        self.assertTrue(is_orthogonal(y_reflection_matrix(-1.0)))
        self.assertFalse(is_orthogonal(uniform_scale_matrix(2.0)))

    def test_simple_shear_parameter(self):
        self.assertEqual(simple_shear_parameter(depth_shear_matrix(-0.7)), -0.7)
        self.assertIsNone(simple_shear_parameter(IDENTITY_3))
        self.assertIsNone(simple_shear_parameter(uniform_scale_matrix(2.0)))
        self.assertIsNone(
            simple_shear_parameter(((2.0, 0.3, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        )
        two = ((1.0, 0.3, 0.2), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        self.assertIsNone(simple_shear_parameter(two))


class StretchTests(unittest.TestCase):
    def test_shear_closed_form_matches_task_formula(self):
        for k in (-5.0, -1.0, -0.44, 0.0, 0.44, 1.0, 2.5, 10.0):
            hi = math.sqrt(1.0 + k * k / 2.0 + abs(k) * math.sqrt(1.0 + k * k / 4.0))
            lo = math.sqrt(1.0 + k * k / 2.0 - abs(k) * math.sqrt(1.0 + k * k / 4.0))
            got = simple_shear_principal_stretches(k)
            self.assertAlmostEqual(got[0], hi, places=13)
            self.assertEqual(got[1], 1.0)
            self.assertAlmostEqual(got[2], lo, places=12)
            self.assertAlmostEqual(got[0] * got[2], 1.0, places=14)

    def test_shear_large_k_is_cancellation_free(self):
        for k in (1e4, 1e6, -1e8):
            got = simple_shear_principal_stretches(k)
            # lambda_min ~ 1/|k| for large |k|.
            self.assertAlmostEqual(got[2] * abs(k), 1.0, places=6)
            self.assertGreater(got[2], 0.0)
            self.assertAlmostEqual(got[0] * got[2], 1.0, places=14)

    def test_methods(self):
        self.assertEqual(principal_stretch_method(yaw_matrix(0.3)), "orthogonal")
        self.assertEqual(
            principal_stretch_method(uniform_scale_matrix(2.0)), "diagonal"
        )
        self.assertEqual(
            principal_stretch_method(depth_shear_matrix(0.3)), "simple-shear"
        )
        general = ((1.0, 0.2, 0.3), (0.1, 1.0, 0.0), (0.0, 0.4, 1.0))
        self.assertEqual(principal_stretch_method(general), "symmetric-cubic")

    def test_stretches_by_family(self):
        self.assertEqual(principal_stretches(roll_matrix(2.2)), (1.0, 1.0, 1.0))
        self.assertEqual(
            principal_stretches(x_reflection_matrix(-1.0)), (1.0, 1.0, 1.0)
        )
        self.assertEqual(
            principal_stretches(((0.5, 0.0, 0.0), (0.0, -3.0, 0.0), (0.0, 0.0, 2.0))),
            (3.0, 2.0, 0.5),
        )
        self.assertEqual(
            principal_stretches(simple_shear_matrix(1.0, 2, 0)),
            simple_shear_principal_stretches(1.0),
        )
        self.assertEqual(
            principal_stretches(plane_projection_matrix(0.0)), (1.0, 1.0, 0.0)
        )
        self.assertEqual(
            principal_stretches(line_projection_matrix(0.0)), (1.0, 0.0, 0.0)
        )
        self.assertEqual(principal_stretches(ZERO_3), (0.0, 0.0, 0.0))

    def test_general_stretches_against_invariants(self):
        cases = (
            ((1.0, 0.2, 0.3), (0.1, 1.0, 0.0), (0.0, 0.4, 1.0)),
            ((2.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0)),
            matmul(yaw_matrix(0.4), matmul(depth_shear_matrix(0.7), roll_matrix(-0.2))),
            matmul(pitch_matrix(1.0), uniform_scale_matrix(1.5)),
            ((1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
            ((1.0, 2.0, 3.0), (2.0, 4.0, 6.0), (3.0, 6.0, 9.0)),
        )
        for f in cases:
            with self.subTest(f=f):
                lam = principal_stretches(f)
                self.assertGreaterEqual(lam[0], lam[1])
                self.assertGreaterEqual(lam[1], lam[2])
                self.assertGreaterEqual(lam[2], 0.0)
                sq = [x * x for x in lam]
                i1, i2, i3 = principal_invariants(f)
                self.assertAlmostEqual(sum(sq), i1, places=10)
                self.assertAlmostEqual(
                    sq[0] * sq[1] + sq[1] * sq[2] + sq[2] * sq[0], i2, places=10
                )
                self.assertAlmostEqual(sq[0] * sq[1] * sq[2], i3, places=10)

    def test_rotated_diagonal_general_path(self):
        f = matmul(yaw_matrix(0.8), ((3.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 0.5)))
        lam = principal_stretches(f)
        for got, want in zip(lam, (3.0, 2.0, 0.5)):
            self.assertAlmostEqual(got, want, places=12)

    def test_negative_eigenvalue_roundoff_is_clamped(self):
        with mock.patch.object(
            ref, "_symmetric_eigenvalues", return_value=(4.0, 1.0, -1e-16)
        ):
            general = ((1.0, 0.2, 0.3), (0.1, 1.0, 0.0), (0.0, 0.4, 1.0))
            self.assertEqual(principal_stretches(general), (2.0, 1.0, 0.0))
        with (
            mock.patch.object(
                ref, "_symmetric_eigenvalues", return_value=(4.0, 1.0, -1.0)
            ),
            self.assertRaises(ValueError),
        ):
            principal_stretches(general)
        with (
            mock.patch.object(
                ref, "_symmetric_eigenvalues", return_value=(math.inf, 1.0, 1.0)
            ),
            self.assertRaises(ValueError),
        ):
            principal_stretches(general)

    def test_symmetric_eigenvalues_diagonal(self):
        self.assertEqual(
            ref._symmetric_eigenvalues(
                ((2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 1.0))
            ),
            (2.0, 3.0, 1.0),
        )


class SummaryAndPresetTests(unittest.TestCase):
    def test_summary_fields(self):
        st = deformation_state_3d(depth_shear_matrix(0.44))
        self.assertIsInstance(st, DeformationState3D)
        self.assertEqual(st.deformation_gradient, depth_shear_matrix(0.44))
        self.assertEqual(st.volume_ratio, 1.0)
        self.assertEqual(st.orientation, "proper")
        self.assertEqual(st.rank, 3)
        self.assertEqual(st.matrix_class, CLASS_ISOCHORIC)
        self.assertEqual(st.stretch_method, "simple-shear")
        self.assertEqual(
            st.right_cauchy_green, right_cauchy_green(st.deformation_gradient)
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            st.rank = 1  # frozen

    def test_presets_catalog(self):
        self.assertEqual(len(TRANSFORM_3D_PRESETS), 10)
        names = [p.name for p in TRANSFORM_3D_PRESETS]
        self.assertEqual(
            names,
            [
                "yaw",
                "roll",
                "pitch",
                "depth_shear",
                "volume_fixed",
                "uniform_scale",
                "x_reflection",
                "y_reflection",
                "plane_projection",
                "line_projection",
            ],
        )
        expected_class = {
            "yaw": CLASS_ROTATION,
            "roll": CLASS_ROTATION,
            "pitch": CLASS_ROTATION,
            "depth_shear": CLASS_ISOCHORIC,
            "volume_fixed": CLASS_ISOCHORIC,
            "uniform_scale": CLASS_INVERTIBLE,
            "x_reflection": CLASS_IMPROPER_ORTHOGONAL,
            "y_reflection": CLASS_INVERTIBLE,
            "plane_projection": CLASS_RANK_2,
            "line_projection": CLASS_RANK_1,
        }
        for p in TRANSFORM_3D_PRESETS:
            with self.subTest(p=p.name):
                self.assertEqual(preset_by_name(p.name), p)
                self.assertEqual(matrix_group(p.matrix), expected_class[p.name])
                self.assertEqual(getattr(ref, p.constructor)(p.parameter), p.matrix)
        self.assertEqual(preset_by_name("volume_fixed").video_label, "Volume fixed")
        with self.assertRaises(ValueError):
            preset_by_name("nope")

    def test_determinism(self):
        f = depth_shear_matrix(0.9)
        self.assertEqual(deformation_state_3d(f), deformation_state_3d(f))


if __name__ == "__main__":
    unittest.main()
