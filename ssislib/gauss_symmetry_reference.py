"""Independent Gauss-law symmetry closed-form reference (stdlib only).

SI units: coulomb per metre (C/m), coulomb per square metre (C/m²), metre
(m), volt per metre (V/m). Vacuum permittivity is reused from
``maxwell_vacuum_reference.EPSILON_0``.

The uniformly charged sphere stays in ``gauss_charged_sphere``. The point
charge stays in ``coulomb_point_charge_reference``. This module exposes the
infinite line and the infinite nonconducting sheet.

Sign conventions
----------------
- Infinite line: ``E = λ / (2 π ε₀ r)``. Positive line density gives a
  positive outward radial field.
- Infinite nonconducting sheet: ``E = σ / (2 ε₀)``, independent of distance.
  Positive surface density gives a positive field directed away from the
  sheet on each side. A conducting sheet, whose field is ``σ / ε₀``, is not
  this formula.
"""

from __future__ import annotations

import math

from ssislib.maxwell_vacuum_reference import EPSILON_0
from ssislib.vacuum_validation import _finite

__all__ = (
    "infinite_line_charge_field",
    "infinite_sheet_electric_field",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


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
    return _finite_result(field, "infinite_line_charge_field")


def infinite_sheet_electric_field(
    surface_density_c_per_m2: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return the signed nonconducting-sheet field ``E = σ / (2 ε₀)`` [V/m]."""
    density = _finite(surface_density_c_per_m2, "surface_density_c_per_m2")
    permittivity = _finite(epsilon0, "epsilon0", positive=True)
    return _finite_result(density / (2.0 * permittivity), "infinite_sheet_electric_field")
