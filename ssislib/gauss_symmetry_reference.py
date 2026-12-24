"""Independent Gauss-law symmetry closed-form reference (stdlib only).

SI units: coulomb per metre (C/m), coulomb per square metre (C/m²), metre
(m), volt per metre (V/m). Vacuum permittivity is reused from
``maxwell_vacuum_reference.EPSILON_0``.

The uniformly charged sphere stays in ``gauss_charged_sphere``. The point
charge stays in ``coulomb_point_charge_reference``. This module exposes the
infinite line and the infinite nonconducting sheet.

The potential of an infinite line is the radial integral of that field.
Two opposite lines, ``+λ`` at ``(−d, 0)`` and ``−λ`` at ``(d, 0)``, have
potential proportional to ``ln(r₊ / r₋)``. An equipotential is therefore
a curve of constant distance ratio, the circle of Apollonius. The locus
itself is a geometric identity and is not recomputed here.

Sign conventions
----------------
- Infinite line: ``E = λ / (2 π ε₀ r)``. Positive line density gives a
  positive outward radial field.
- Infinite nonconducting sheet: ``E = σ / (2 ε₀)``, independent of distance.
  Positive surface density gives a positive field directed away from the
  sheet on each side. A conducting sheet, whose field is ``σ / ε₀``, is not
  this formula.
- Line potential decreases outward for positive ``λ``. The pair potential
  is zero on the midplane and at infinity, up to the usual additive constant.
"""

from __future__ import annotations

import math

from ssislib.maxwell_vacuum_reference import EPSILON_0
from ssislib.vacuum_validation import _finite

__all__ = (
    "infinite_line_charge_field",
    "infinite_line_charge_potential_difference",
    "infinite_sheet_electric_field",
    "opposite_line_pair_field",
    "opposite_line_pair_potential",
)


def infinite_line_charge_field(
    linear_density_c_per_m: float,
    radius_m: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return the signed infinite-line field ``E = λ / (2 π ε₀ r)`` [V/m]."""
    density = _finite(linear_density_c_per_m, "linear_density_c_per_m")
    radius = _finite(radius_m, "radius_m", positive=True)
    permittivity = _finite(epsilon0, "epsilon0", positive=True)
    field = density / (2.0 * math.pi * permittivity * radius)
    return _finite(field, "infinite_line_charge_field")


def infinite_line_charge_potential_difference(
    linear_density_c_per_m: float,
    radius_m: float,
    reference_radius_m: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return ``V(r) − V(r_ref) = −∫ E dr`` for one infinite line [V]."""
    radius = _finite(radius_m, "radius_m", positive=True)
    reference = _finite(reference_radius_m, "reference_radius_m", positive=True)
    field_at_reference = infinite_line_charge_field(
        linear_density_c_per_m, reference, epsilon0
    )
    delta = -field_at_reference * reference * math.log(radius / reference)
    return _finite(delta, "infinite_line_charge_potential_difference")


def _pair_radii(
    x_m: float,
    y_m: float,
    half_separation_m: float,
) -> tuple[float, float, float, float, float, float]:
    x = _finite(x_m, "x_m")
    y = _finite(y_m, "y_m")
    half = _finite(half_separation_m, "half_separation_m", positive=True)
    plus_x = x + half
    minus_x = x - half
    radius_plus = math.hypot(plus_x, y)
    radius_minus = math.hypot(minus_x, y)
    if radius_plus == 0.0 or radius_minus == 0.0:
        raise ValueError("pair field is undefined on a line charge")
    return x, y, half, radius_plus, radius_minus, plus_x


def opposite_line_pair_potential(
    x_m: float,
    y_m: float,
    *,
    half_separation_m: float = 1.0,
    linear_density_c_per_m: float = 1.0e-9,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return the pair potential ``−(λ / (2 π ε₀)) ln(r₊ / r₋)`` [V].

    ``+λ`` sits at ``(−d, 0)`` and ``−λ`` at ``(d, 0)``.
    """
    _x, _y, _half, radius_plus, radius_minus, _plus_x = _pair_radii(
        x_m, y_m, half_separation_m
    )
    scale = infinite_line_charge_field(linear_density_c_per_m, 1.0, epsilon0)
    potential = -scale * math.log(radius_plus / radius_minus)
    return _finite(potential, "opposite_line_pair_potential")


def opposite_line_pair_field(
    x_m: float,
    y_m: float,
    *,
    half_separation_m: float = 1.0,
    linear_density_c_per_m: float = 1.0e-9,
    epsilon0: float = EPSILON_0,
) -> tuple[float, float]:
    """Return ``(E_x, E_y)`` of ``+λ`` at ``(−d, 0)`` and ``−λ`` at ``(d, 0)``."""
    _x, y, half, radius_plus, radius_minus, plus_x = _pair_radii(
        x_m, y_m, half_separation_m
    )
    minus_x = _x - half
    field_plus = infinite_line_charge_field(
        linear_density_c_per_m, radius_plus, epsilon0
    )
    field_minus = infinite_line_charge_field(
        -linear_density_c_per_m, radius_minus, epsilon0
    )
    field_x = field_plus * plus_x / radius_plus + field_minus * minus_x / radius_minus
    field_y = field_plus * y / radius_plus + field_minus * y / radius_minus
    return (
        _finite(field_x, "opposite_line_pair_field_x"),
        _finite(field_y, "opposite_line_pair_field_y"),
    )


def infinite_sheet_electric_field(
    surface_density_c_per_m2: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return the signed nonconducting-sheet field ``E = σ / (2 ε₀)`` [V/m]."""
    density = _finite(surface_density_c_per_m2, "surface_density_c_per_m2")
    permittivity = _finite(epsilon0, "epsilon0", positive=True)
    return _finite(density / (2.0 * permittivity), "infinite_sheet_electric_field")
