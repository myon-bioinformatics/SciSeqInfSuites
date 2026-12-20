"""Independent Newtonian point-mass gravitation closed-form reference (stdlib only).

SI units: kilogram (kg), metre (m), newton (N), metre per second squared
(m/s²), joule per kilogram (J/kg). The gravitational constant ``G`` is reused
from ``exam_science_common.G_GRAV``.

Escape speeds stay in the frozen exam catalog
``exam_science_catalog.planetary_escape_orbit``. Keplerian orbital elements
stay in ``ssislib/kepler_orbit_reference.py``. This module does not recompute
those quantities.

Sign conventions
----------------
- Pair force ``F = G m1 m2 / r²`` is the positive magnitude of the mutual
  attraction. Masses and separation are positive.
- Field magnitude ``g = G M / r²`` is positive. It is the acceleration
  magnitude of a test mass toward the source.
- Potential ``Φ = −G M / r`` is negative for a positive mass and is zero at
  infinity.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import G_GRAV
from ssislib.vacuum_validation import _finite

__all__ = (
    "newton_gravitational_field",
    "newton_gravitational_force",
    "newton_gravitational_potential",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def newton_gravitational_force(
    mass1_kg: float,
    mass2_kg: float,
    separation_m: float,
    g_grav: float = G_GRAV,
) -> float:
    """Return the positive attraction magnitude ``F = G m1 m2 / r²`` [N]."""
    mass1 = _finite(mass1_kg, "mass1_kg", positive=True)
    mass2 = _finite(mass2_kg, "mass2_kg", positive=True)
    radius = _finite(separation_m, "separation_m", positive=True)
    grav = _finite(g_grav, "g_grav", positive=True)
    force = grav * mass1 * mass2 / (radius * radius)
    return _finite_result(force, "newton_gravitational_force")


def newton_gravitational_field(
    mass_kg: float,
    radius_m: float,
    g_grav: float = G_GRAV,
) -> float:
    """Return the gravitational field magnitude ``g = G M / r²`` [m/s²]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    grav = _finite(g_grav, "g_grav", positive=True)
    field = grav * mass / (radius * radius)
    return _finite_result(field, "newton_gravitational_field")


def newton_gravitational_potential(
    mass_kg: float,
    radius_m: float,
    g_grav: float = G_GRAV,
) -> float:
    """Return the gravitational potential ``Φ = −G M / r`` [J/kg], zero at infinity."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    grav = _finite(g_grav, "g_grav", positive=True)
    potential = -grav * mass / radius
    return _finite_result(potential, "newton_gravitational_potential")
