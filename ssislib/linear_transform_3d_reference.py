"""Closed-form 3D linear-transform and continuum-mechanics reference (stdlib only).

Source: the @mathelirium animation "Linear Algebra in action"
(https://x.com/mathelirium/status/2136819445154603510), which shows ten 3x3
linear transformations acting on a bird model, each displayed with its matrix
and determinant:

1. Yaw, R_y(theta); 2. Roll, R_x(theta); 3. Pitch, R_z(theta);
4. Depth shear, [[1, 0, k], [0, 1, 0], [0, 0, 1]];
5. Volume fixed, diag(s, 1/s**2, s); 6. Uniform scale, diag(s, s, s);
7. Reflection in x, diag(t, 1, 1); 8. Reflection in y, diag(1, t, 1);
9. Onto a plane, diag(1, 1, t); 10. Onto a line, diag(1, t, t).

The axis names follow the video labels: yaw turns about the vertical y axis,
roll about the longitudinal x axis and pitch about the lateral z axis.

A 3x3 matrix is treated as a homogeneous deformation gradient F mapping a
reference point X to x = F X. Matrices are tuples of three row tuples.
Provided closed forms:

- signed volume ratio J = det(F) and orientation (proper, improper,
  singular);
- rank and matrix-group class (SO(3), O(3)\\SO(3), SL(3), GL(3),
  rank-2, rank-1, rank-0);
- right Cauchy-Green tensor C = F^T F, Green-Lagrange strain
  E = (C - I) / 2 and the principal invariants (I1, I2, I3) of C;
- principal stretches (singular values of F) in closed form for diagonal,
  orthogonal and simple-shear gradients, including the depth-shear values
  sqrt(1 + k^2/2 +/- |k| sqrt(1 + k^2/4)) and 1 written without
  cancellation, plus the general symmetric 3x3 eigenproblem (trigonometric
  solution) for every other gradient;
- deformation_state_3d summary and the preset catalog
  TRANSFORM_3D_PRESETS.

All inputs must be finite real numbers (bool is rejected). Results are
deterministic. Classification uses a relative tolerance on the matrix scale.
This module does not render or animate anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Matrix3 = tuple[
    tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]
Vector3 = tuple[float, float, float]

SOURCE_URL = "https://x.com/mathelirium/status/2136819445154603510"
DEFAULT_TOLERANCE = 1e-9

IDENTITY_3: Matrix3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

ORIENTATION_PROPER = "proper"
ORIENTATION_IMPROPER = "improper"
ORIENTATION_SINGULAR = "singular"

CLASS_ROTATION = "SO(3)"
CLASS_IMPROPER_ORTHOGONAL = "O(3)\\SO(3)"
CLASS_ISOCHORIC = "SL(3)"
CLASS_INVERTIBLE = "GL(3)"
CLASS_RANK_2 = "rank-2"
CLASS_RANK_1 = "rank-1"
CLASS_RANK_0 = "rank-0"


def _finite(value: object, name: str) -> float:
    """Return value as a finite float, rejecting bools and non-numbers."""
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)  # type: ignore[arg-type]
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _result(value: float, name: str) -> float:
    """Return a computed float, raising ValueError when it overflowed."""
    if not math.isfinite(value):
        raise ValueError(f"{name} overflowed to a non-finite value")
    return value


def _tolerance(value: object) -> float:
    tol = _finite(value, "tolerance")
    if not 0.0 <= tol < 1.0:
        raise ValueError("tolerance must satisfy 0 <= tolerance < 1")
    return tol


def as_matrix3(matrix: object) -> Matrix3:
    """Validate and return a 3x3 matrix as a tuple of three float row tuples."""
    if type(matrix) not in (list, tuple) or len(matrix) != 3:  # type: ignore[arg-type]
        raise ValueError("matrix must be a 3x3 sequence of rows")
    rows = []
    for i, row in enumerate(matrix):  # type: ignore[call-overload]
        if type(row) not in (list, tuple) or len(row) != 3:
            raise ValueError(f"matrix row {i} must contain exactly 3 entries")
        rows.append(tuple(_finite(v, f"matrix[{i}][{j}]") for j, v in enumerate(row)))
    return (rows[0], rows[1], rows[2])  # type: ignore[return-value]


def _as_vector3(vector: object) -> Vector3:
    if type(vector) not in (list, tuple) or len(vector) != 3:  # type: ignore[arg-type]
        raise ValueError("vector must contain exactly 3 entries")
    x, y, z = vector  # type: ignore[misc]
    return (_finite(x, "vector[0]"), _finite(y, "vector[1]"), _finite(z, "vector[2]"))


def _scale(f: Matrix3) -> float:
    return max(abs(v) for row in f for v in row)


# ---------------------------------------------------------------------------
# Matrix constructors for the ten video transforms
# ---------------------------------------------------------------------------


def yaw_matrix(theta_rad: float) -> Matrix3:
    """Return the yaw rotation R_y(theta) about the vertical y axis.

    [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]].
    """
    t = _finite(theta_rad, "theta_rad")
    c, s = math.cos(t), math.sin(t)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def roll_matrix(theta_rad: float) -> Matrix3:
    """Return the roll rotation R_x(theta) about the longitudinal x axis.

    [[1, 0, 0], [0, cos, -sin], [0, sin, cos]].
    """
    t = _finite(theta_rad, "theta_rad")
    c, s = math.cos(t), math.sin(t)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def pitch_matrix(theta_rad: float) -> Matrix3:
    """Return the pitch rotation R_z(theta) about the lateral z axis.

    [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]].
    """
    t = _finite(theta_rad, "theta_rad")
    c, s = math.cos(t), math.sin(t)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def depth_shear_matrix(k: float) -> Matrix3:
    """Return the depth shear [[1, 0, k], [0, 1, 0], [0, 0, 1]]."""
    k = _finite(k, "k")
    return ((1.0, 0.0, k), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def simple_shear_matrix(k: float, row: int, column: int) -> Matrix3:
    """Return the identity with k placed at off-diagonal (row, column)."""
    k = _finite(k, "k")
    if (
        type(row) is not int
        or type(column) is not int
        or not (0 <= row < 3 and 0 <= column < 3)
    ):
        raise ValueError("row and column must be integers in 0..2")
    if row == column:
        raise ValueError("a simple shear needs an off-diagonal position")
    rows = [list(r) for r in IDENTITY_3]
    rows[row][column] = k
    return tuple(tuple(r) for r in rows)  # type: ignore[return-value]


def _diagonal(a: float, b: float, c: float) -> Matrix3:
    return ((a, 0.0, 0.0), (0.0, b, 0.0), (0.0, 0.0, c))


def isochoric_stretch_matrix(s: float) -> Matrix3:
    """Return the volume-fixed stretch diag(s, 1/s**2, s) for s > 0."""
    s = _finite(s, "s")
    if s <= 0.0:
        raise ValueError("s must be positive")
    square = s * s
    if square == 0.0:
        raise ValueError("s**2 underflowed to zero")
    lateral = _result(1.0 / square, "1/s**2")
    if lateral == 0.0:
        raise ValueError("1/s**2 underflowed to zero")
    return _diagonal(s, lateral, s)


def uniform_scale_matrix(s: float) -> Matrix3:
    """Return the uniform scale diag(s, s, s)."""
    s = _finite(s, "s")
    return _diagonal(s, s, s)


def x_reflection_matrix(t: float) -> Matrix3:
    """Return the x-axis scaling/reflection diag(t, 1, 1)."""
    t = _finite(t, "t")
    return _diagonal(t, 1.0, 1.0)


def y_reflection_matrix(t: float) -> Matrix3:
    """Return the y-axis scaling/reflection diag(1, t, 1)."""
    t = _finite(t, "t")
    return _diagonal(1.0, t, 1.0)


def plane_projection_matrix(t: float) -> Matrix3:
    """Return the projection family diag(1, 1, t) onto the xy plane (t = 0)."""
    t = _finite(t, "t")
    return _diagonal(1.0, 1.0, t)


def line_projection_matrix(t: float) -> Matrix3:
    """Return the projection family diag(1, t, t) onto the x axis (t = 0)."""
    t = _finite(t, "t")
    return _diagonal(1.0, t, t)


# ---------------------------------------------------------------------------
# Basic matrix algebra
# ---------------------------------------------------------------------------


def apply_transform(matrix: object, vector: object) -> Vector3:
    """Return F x for a 3-vector x."""
    f = as_matrix3(matrix)
    v = _as_vector3(vector)
    return tuple(  # type: ignore[return-value]
        _result(math.sumprod(row, v), "apply_transform") for row in f
    )


def transpose(matrix: object) -> Matrix3:
    """Return F^T."""
    f = as_matrix3(matrix)
    return tuple(tuple(f[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def matmul(a: object, b: object) -> Matrix3:
    """Return the matrix product A B."""
    x = as_matrix3(a)
    y = as_matrix3(b)
    return tuple(  # type: ignore[return-value]
        tuple(
            _result(math.sumprod(x[i], (y[0][j], y[1][j], y[2][j])), "matmul")
            for j in range(3)
        )
        for i in range(3)
    )


def determinant(matrix: object) -> float:
    """Return det(F), the signed volume ratio J."""
    f = as_matrix3(matrix)
    (a, b, c), (d, e, g), (h, i, j) = f
    det = a * (e * j - g * i) - b * (d * j - g * h) + c * (d * i - e * h)
    return _result(det, "determinant")


def _minors_2x2(f: Matrix3) -> list[float]:
    minors = []
    for r0 in range(3):
        for r1 in range(r0 + 1, 3):
            for c0 in range(3):
                for c1 in range(c0 + 1, 3):
                    minors.append(f[r0][c0] * f[r1][c1] - f[r0][c1] * f[r1][c0])
    return minors


def matrix_rank(matrix: object, tolerance: float = DEFAULT_TOLERANCE) -> int:
    """Return the rank (0, 1, 2 or 3) of F using scale-relative tolerances."""
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    scale = _scale(f)
    if scale == 0.0:
        return 0
    det = determinant(f)
    if abs(det) > tol * scale**3:
        return 3
    if any(abs(m) > tol * scale * scale for m in _minors_2x2(f)):
        return 2
    return 1


def signed_volume_ratio(matrix: object) -> float:
    """Return the signed volume ratio J = det(F)."""
    return determinant(matrix)


def orientation(matrix: object, tolerance: float = DEFAULT_TOLERANCE) -> str:
    """Classify orientation as proper (J > 0), improper (J < 0) or singular."""
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    if matrix_rank(f, tol) < 3:
        return ORIENTATION_SINGULAR
    return ORIENTATION_PROPER if determinant(f) > 0.0 else ORIENTATION_IMPROPER


def right_cauchy_green(matrix: object) -> Matrix3:
    """Return the right Cauchy-Green tensor C = F^T F."""
    f = as_matrix3(matrix)
    return matmul(transpose(f), f)


def green_lagrange_strain(matrix: object) -> Matrix3:
    """Return the Green-Lagrange strain E = (C - I) / 2."""
    c = right_cauchy_green(matrix)
    return tuple(  # type: ignore[return-value]
        tuple((c[i][j] - (1.0 if i == j else 0.0)) / 2.0 for j in range(3))
        for i in range(3)
    )


def principal_invariants(matrix: object) -> tuple[float, float, float]:
    """Return (I1, I2, I3) of C = F^T F.

    I1 = tr(C), I2 = (tr(C)^2 - tr(C^2)) / 2 and I3 = det(C) = J^2.
    """
    c = right_cauchy_green(matrix)
    i1 = _result(c[0][0] + c[1][1] + c[2][2], "I1")
    tr_c2 = _result(
        sum(c[i][j] * c[j][i] for i in range(3) for j in range(3)), "tr(C^2)"
    )
    i2 = _result((i1 * i1 - tr_c2) / 2.0, "I2")
    j = determinant(matrix)
    i3 = _result(j * j, "I3")
    return (i1, i2, i3)


def is_orthogonal(matrix: object, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """Return True when F^T F equals the identity within a relative tolerance."""
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    c = right_cauchy_green(f)
    scale = max(1.0, _scale(c))
    return all(
        abs(c[i][j] - (1.0 if i == j else 0.0)) <= tol * scale
        for i in range(3)
        for j in range(3)
    )


def is_diagonal(matrix: object, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """Return True when every off-diagonal entry is zero within a relative tolerance."""
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    scale = _scale(f)
    return all(
        abs(f[i][j]) <= tol * scale for i in range(3) for j in range(3) if i != j
    )


def simple_shear_parameter(
    matrix: object, tolerance: float = DEFAULT_TOLERANCE
) -> float | None:
    """Return k if F is the identity plus one off-diagonal entry k, else None."""
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    scale = max(1.0, _scale(f))
    if any(abs(f[i][i] - 1.0) > tol * scale for i in range(3)):
        return None
    off = [
        f[i][j]
        for i in range(3)
        for j in range(3)
        if i != j and abs(f[i][j]) > tol * scale
    ]
    if len(off) != 1:
        return None
    return off[0]


def matrix_group(matrix: object, tolerance: float = DEFAULT_TOLERANCE) -> str:
    """Classify F by rank and matrix group.

    Singular gradients give rank-2 (plane collapse), rank-1 (line
    collapse) or rank-0 (point collapse). Invertible gradients give
    SO(3) (proper rotation), O(3)\\SO(3) (improper orthogonal), SL(3)
    (isochoric, det = +1, not a rotation) or GL(3).
    """
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    rank = matrix_rank(f, tol)
    if rank == 0:
        return CLASS_RANK_0
    if rank == 1:
        return CLASS_RANK_1
    if rank == 2:
        return CLASS_RANK_2
    det = determinant(f)
    if is_orthogonal(f, tol):
        return CLASS_ROTATION if det > 0.0 else CLASS_IMPROPER_ORTHOGONAL
    if abs(det - 1.0) <= tol * max(1.0, abs(det)):
        return CLASS_ISOCHORIC
    return CLASS_INVERTIBLE


# ---------------------------------------------------------------------------
# Principal stretches
# ---------------------------------------------------------------------------


def _descending(values: tuple[float, float, float]) -> tuple[float, float, float]:
    a, b, c = sorted(values, reverse=True)
    return (a, b, c)


def simple_shear_principal_stretches(k: float) -> tuple[float, float, float]:
    """Return the principal stretches of a simple shear with amount k.

    The squared stretches are 1 + k^2/2 + |k| sqrt(1 + k^2/4), 1 and its
    reciprocal. The smaller stretch is 1 / lambda_max, so no cancellation
    occurs for large |k|.
    """
    k = _finite(k, "k")
    ak = abs(k)
    lam_max_sq = _result(
        1.0 + 0.5 * k * k + ak * math.hypot(1.0, k / 2.0), "shear stretch"
    )
    lam_max = math.sqrt(lam_max_sq)
    return (lam_max, 1.0, 1.0 / lam_max)


def _symmetric_eigenvalues(c: Matrix3) -> tuple[float, float, float]:
    """Eigenvalues of a symmetric 3x3 matrix (Smith's trigonometric method)."""
    q = (c[0][0] + c[1][1] + c[2][2]) / 3.0
    p1 = c[0][1] ** 2 + c[0][2] ** 2 + c[1][2] ** 2
    if p1 == 0.0:
        return (c[0][0], c[1][1], c[2][2])
    p2 = (c[0][0] - q) ** 2 + (c[1][1] - q) ** 2 + (c[2][2] - q) ** 2 + 2.0 * p1
    p = math.sqrt(p2 / 6.0)
    b = [[(c[i][j] - (q if i == j else 0.0)) / p for j in range(3)] for i in range(3)]
    det_b = (
        b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0])
    )
    r = min(1.0, max(-1.0, det_b / 2.0))
    phi = math.acos(r) / 3.0
    eig1 = q + 2.0 * p * math.cos(phi)
    eig3 = q + 2.0 * p * math.cos(phi + 2.0 * math.pi / 3.0)
    eig2 = 3.0 * q - eig1 - eig3
    return (eig1, eig2, eig3)


def principal_stretch_method(
    matrix: object, tolerance: float = DEFAULT_TOLERANCE
) -> str:
    """Return which closed form principal_stretches uses for F.

    One of orthogonal, diagonal, simple-shear or symmetric-cubic.
    """
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    if is_orthogonal(f, tol):
        return "orthogonal"
    if is_diagonal(f, tol):
        return "diagonal"
    if simple_shear_parameter(f, tol) is not None:
        return "simple-shear"
    return "symmetric-cubic"


def principal_stretches(
    matrix: object, tolerance: float = DEFAULT_TOLERANCE
) -> tuple[float, float, float]:
    """Return the principal stretches (lambda1 >= lambda2 >= lambda3 >= 0) of F.

    Closed forms: orthogonal gradients give (1, 1, 1); diagonal gradients
    give the sorted absolute diagonal entries; simple shears use
    simple_shear_principal_stretches; any other gradient uses the square
    roots of the eigenvalues of C = F^T F.
    """
    f = as_matrix3(matrix)
    method = principal_stretch_method(f, tolerance)
    if method == "orthogonal":
        return (1.0, 1.0, 1.0)
    if method == "diagonal":
        return _descending((abs(f[0][0]), abs(f[1][1]), abs(f[2][2])))
    if method == "simple-shear":
        k = simple_shear_parameter(f, tolerance)
        return simple_shear_principal_stretches(k)  # type: ignore[arg-type]
    c = right_cauchy_green(f)
    eigs = _symmetric_eigenvalues(c)
    scale = max(1.0, _scale(c))
    stretches = []
    for e in eigs:
        _result(e, "eigenvalue")
        if e < 0.0:
            if e < -1e-12 * scale:
                raise ValueError("C = F^T F has a negative eigenvalue")
            e = 0.0
        stretches.append(math.sqrt(e))
    return _descending((stretches[0], stretches[1], stretches[2]))


# ---------------------------------------------------------------------------
# Summary and preset catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeformationState3D:
    """Closed-form continuum-mechanics summary of a 3x3 deformation gradient."""

    deformation_gradient: Matrix3
    volume_ratio: float
    orientation: str
    rank: int
    matrix_class: str
    right_cauchy_green: Matrix3
    green_lagrange_strain: Matrix3
    invariants: tuple[float, float, float]
    principal_stretches: tuple[float, float, float]
    stretch_method: str


def deformation_state_3d(
    matrix: object, tolerance: float = DEFAULT_TOLERANCE
) -> DeformationState3D:
    """Return the :class:DeformationState3D summary of F."""
    f = as_matrix3(matrix)
    tol = _tolerance(tolerance)
    return DeformationState3D(
        deformation_gradient=f,
        volume_ratio=determinant(f),
        orientation=orientation(f, tol),
        rank=matrix_rank(f, tol),
        matrix_class=matrix_group(f, tol),
        right_cauchy_green=right_cauchy_green(f),
        green_lagrange_strain=green_lagrange_strain(f),
        invariants=principal_invariants(f),
        principal_stretches=principal_stretches(f, tol),
        stretch_method=principal_stretch_method(f, tol),
    )


@dataclass(frozen=True)
class Transform3DPreset:
    """One of the ten video transforms with a representative displayed parameter."""

    name: str
    video_label: str
    constructor: str
    parameter_name: str
    parameter: float
    matrix: Matrix3


def _preset(name: str, label: str, ctor, pname: str, value: float) -> Transform3DPreset:
    return Transform3DPreset(name, label, ctor.__name__, pname, value, ctor(value))


TRANSFORM_3D_PRESETS: tuple[Transform3DPreset, ...] = (
    _preset("yaw", "Yaw", yaw_matrix, "theta_rad", math.atan2(0.80, 0.61)),
    _preset("roll", "Roll", roll_matrix, "theta_rad", math.atan2(0.80, 0.61)),
    _preset("pitch", "Pitch", pitch_matrix, "theta_rad", math.atan2(0.22, 0.98)),
    _preset("depth_shear", "Depth shear", depth_shear_matrix, "k", 0.44),
    _preset("volume_fixed", "Volume fixed", isochoric_stretch_matrix, "s", 1.19),
    _preset("uniform_scale", "Uniform scale", uniform_scale_matrix, "s", 0.57),
    _preset("x_reflection", "Reflection", x_reflection_matrix, "t", -1.0),
    _preset("y_reflection", "Reflection", y_reflection_matrix, "t", 0.54),
    _preset("plane_projection", "Onto a plane", plane_projection_matrix, "t", 0.0),
    _preset("line_projection", "Onto a line", line_projection_matrix, "t", 0.0),
)


def preset_by_name(name: str) -> Transform3DPreset:
    """Return the preset with the given name."""
    for preset in TRANSFORM_3D_PRESETS:
        if preset.name == name:
            return preset
    raise ValueError(f"unknown preset {name!r}")
