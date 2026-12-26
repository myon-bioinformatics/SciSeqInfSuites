"""Closed-form 2D continuum deformation and Jacobian fold reference (stdlib only).

The map named by the short "The Jacobian can crush a square" is the plane
deformation

    f(x, y) = (u, v) = (x^2 + y, x y)

Its deformation gradient is the Jacobian matrix

    F = J(x, y) = [[2x, 1], [y, x]],    det F = 2x^2 - y

so a small material square changes area by ``|det F|`` and keeps its
orientation when ``det F > 0`` (``y < 2x^2``), collapses to a line on the
fold curve ``y = 2x^2`` and is flipped when ``det F < 0`` (``y > 2x^2``).
The image of the fold curve is the envelope (caustic)

    (u, v) = (3x^2, 2x^3),    4u^3 = 27v^2

Coordinate lines have closed-form images: a horizontal line ``y = const``
maps to the parabola ``u = v^2 / y^2 + y`` (for ``y = 0`` to the ray
``v = 0, u >= 0``), and a vertical line ``x = const`` maps to the straight
line ``v = x (u - x^2)``.

Continuum quantities use the right Cauchy-Green tensor ``C = F^T F``:

    C = [[4x^2 + y^2, x (y + 2)], [x (y + 2), 1 + x^2]]

The principal stretches are the singular values ``sigma1 >= sigma2 >= 0`` of
F, with ``sigma1^2 + sigma2^2 = tr C`` and ``sigma1 sigma2 = |det F|``. The
smaller stretch is computed as ``|det F| / sigma1`` so it stays exact on the
fold, where ``det F = 0`` and ``sigma2 = 0``. The Green-Lagrange strain is
``E = (C - I) / 2``.

Coordinates are dimensionless material coordinates. This module does not
integrate a continuum simulation, draw a grid, or invert the map. Finite
inputs reuse ``ssislib.vacuum_validation._finite``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "REPRESENTATIVE_POINTS",
    "SOURCE_LINE",
    "area_ratio",
    "caustic_point",
    "caustic_residual",
    "deformation_gradient",
    "fold_curve_y",
    "green_lagrange_strain",
    "horizontal_line_image_u",
    "jacobian_determinant",
    "jacobian_fold_facts",
    "jacobian_fold_state",
    "map_point",
    "on_horizontal_line_image",
    "orientation_sign",
    "principal_stretches",
    "right_cauchy_green",
    "vertical_line_image_v",
)

SOURCE_LINE = "https://x.com/matheorems/status/2136165015539593306"

# (x, y, u, v, det F) as shown by the source short.
REPRESENTATIVE_POINTS = (
    (1.0, 1.0, 2.0, 1.0, 1.0),
    (2.0, 1.0, 5.0, 2.0, 7.0),
    (1.0, 2.0, 3.0, 2.0, 0.0),
    (2.0, 2.0, 6.0, 4.0, 6.0),
    (1.5, 1.0, 3.25, 1.5, 3.5),
    (0.5, 3.0, 3.25, 1.5, -2.5),
)

Matrix2 = tuple[tuple[float, float], tuple[float, float]]


def _point(x, y) -> tuple[float, float]:
    return _finite(x, "x"), _finite(y, "y")


def _result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite")
    return value


def _matrix_result(rows, name: str) -> Matrix2:
    return tuple(tuple(_result(value, name) for value in row) for row in rows)


def map_point(x: float, y: float) -> tuple[float, float]:
    """Return ``f(x, y) = (x^2 + y, x y)``."""
    x, y = _point(x, y)
    return _result(x * x + y, "u"), _result(x * y, "v")


def deformation_gradient(x: float, y: float) -> Matrix2:
    """Return the deformation gradient ``F = [[2x, 1], [y, x]]``."""
    x, y = _point(x, y)
    return _matrix_result(((2.0 * x, 1.0), (y, x)), "deformation_gradient")


def jacobian_determinant(x: float, y: float) -> float:
    """Return ``det F = 2x^2 - y`` (signed local area ratio)."""
    x, y = _point(x, y)
    return _result(2.0 * x * x - y, "jacobian_determinant")


def area_ratio(x: float, y: float) -> float:
    """Return the local area ratio ``|det F| = |2x^2 - y|``."""
    return abs(jacobian_determinant(x, y))


def orientation_sign(x: float, y: float) -> int:
    """Return +1 (preserved), 0 (on the fold) or -1 (flipped)."""
    det = jacobian_determinant(x, y)
    if det > 0.0:
        return 1
    if det < 0.0:
        return -1
    return 0


def fold_curve_y(x: float) -> float:
    """Return ``y = 2x^2``, the fold (singular) curve."""
    x = _finite(x, "x")
    return _result(2.0 * x * x, "fold_curve_y")


def caustic_point(x: float) -> tuple[float, float]:
    """Return the fold image ``(u, v) = (3x^2, 2x^3)`` for the fold point ``(x, 2x^2)``."""
    x = _finite(x, "x")
    return _result(3.0 * x * x, "u"), _result(2.0 * x * x * x, "v")


def caustic_residual(u: float, v: float) -> float:
    """Return ``4u^3 - 27v^2``, zero on the caustic ``4u^3 = 27v^2``."""
    u = _finite(u, "u")
    v = _finite(v, "v")
    return _result(4.0 * u * u * u - 27.0 * v * v, "caustic_residual")


def horizontal_line_image_u(v: float, y: float) -> float:
    """Return ``u = v^2 / y^2 + y`` on the image of the horizontal line ``y = const``.

    For ``y = 0`` the image is the ray ``v = 0, u >= 0`` and ``u`` is not a
    function of ``v``; that case raises ValueError. Use
    ``on_horizontal_line_image`` to test points on the ray.
    """
    v = _finite(v, "v")
    y = _finite(y, "y")
    if y == 0.0:
        raise ValueError("y = 0 maps to the ray v = 0, u >= 0; u is not a function of v")
    return _result((v / y) * (v / y) + y, "u")


def on_horizontal_line_image(u: float, v: float, y: float) -> bool:
    """True when ``(u, v)`` lies on the image of the horizontal line ``y = const``.

    Exact predicate: ``u == v^2 / y^2 + y``, or for ``y = 0`` the ray
    ``v == 0 and u >= 0``.
    """
    u = _finite(u, "u")
    v = _finite(v, "v")
    y = _finite(y, "y")
    if y == 0.0:
        return v == 0.0 and u >= 0.0
    return u == _result((v / y) * (v / y) + y, "u")


def vertical_line_image_v(u: float, x: float) -> float:
    """Return ``v = x (u - x^2)`` on the image of the vertical line ``x = const``."""
    u = _finite(u, "u")
    x = _finite(x, "x")
    return _result(x * (u - x * x), "v")


def right_cauchy_green(x: float, y: float) -> Matrix2:
    """Return ``C = F^T F = [[4x^2 + y^2, x (y + 2)], [x (y + 2), 1 + x^2]]``."""
    x, y = _point(x, y)
    off = x * (y + 2.0)
    return _matrix_result(((4.0 * x * x + y * y, off), (off, 1.0 + x * x)), "right_cauchy_green")


def principal_stretches(x: float, y: float) -> tuple[float, float]:
    """Return ``(sigma1, sigma2)`` with ``sigma1 >= sigma2 >= 0``, the singular values of F.

    With ``a = hypot(3x, y - 1)`` and ``b = hypot(x, y + 1)``,
    ``a^2 = tr C + 2 det F`` and ``b^2 = tr C - 2 det F``, so
    ``a + b = sqrt(tr C + 2 |det F|) + sqrt(tr C - 2 |det F|)`` for either
    sign of ``det F`` and ``sigma1 = (a + b) / 2``. Only non-negative terms
    are added, so there is no cancellation near the points ``(0, -1)`` and
    ``(0, 1)`` where the stretches are equal. Also
    ``a + b >= |y - 1| + |y + 1| >= 2``, so ``sigma1 >= 1`` always.
    ``sigma2 = |det F| / sigma1`` keeps ``sigma2`` exact (zero) on the fold.
    """
    x, y = _point(x, y)
    abs_det = area_ratio(x, y)
    a = math.hypot(3.0 * x, y - 1.0)
    b = math.hypot(x, y + 1.0)
    sigma1 = 0.5 * (a + b)
    sigma2 = abs_det / sigma1
    return _result(sigma1, "sigma1"), _result(sigma2, "sigma2")


def green_lagrange_strain(x: float, y: float) -> Matrix2:
    """Return the Green-Lagrange strain ``E = (C - I) / 2``."""
    (c11, c12), (c21, c22) = right_cauchy_green(x, y)
    return _matrix_result(
        ((0.5 * (c11 - 1.0), 0.5 * c12), (0.5 * c21, 0.5 * (c22 - 1.0))),
        "green_lagrange_strain",
    )


def jacobian_fold_state(x: float, y: float) -> dict[str, object]:
    """Return the closed-form deformation state at the material point ``(x, y)``."""
    x, y = _point(x, y)
    sigma1, sigma2 = principal_stretches(x, y)
    sign = orientation_sign(x, y)
    return {
        "x": x,
        "y": y,
        "image": map_point(x, y),
        "deformation_gradient": deformation_gradient(x, y),
        "jacobian_determinant": jacobian_determinant(x, y),
        "area_ratio": area_ratio(x, y),
        "orientation_sign": sign,
        "region": {1: "preserved", 0: "fold", -1: "flipped"}[sign],
        "right_cauchy_green": right_cauchy_green(x, y),
        "principal_stretches": (sigma1, sigma2),
        "green_lagrange_strain": green_lagrange_strain(x, y),
    }


def jacobian_fold_facts() -> dict[str, object]:
    """Return labels for the Jacobian fold closed forms."""
    return {
        "kind": "jacobian-fold",
        "map": "f(x, y) = (x^2 + y, x y)",
        "deformation_gradient": "F = [[2x, 1], [y, x]]",
        "determinant": "det F = 2x^2 - y",
        "fold_curve": "y = 2x^2",
        "caustic": "(u, v) = (3x^2, 2x^3); 4u^3 = 27v^2",
        "horizontal_line_image": "u = v^2 / y^2 + y (y = 0: ray v = 0, u >= 0)",
        "vertical_line_image": "v = x (u - x^2)",
        "representative_points": REPRESENTATIVE_POINTS,
        "source": SOURCE_LINE,
    }
