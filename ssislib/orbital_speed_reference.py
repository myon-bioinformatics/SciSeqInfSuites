"""Independent circular-orbit and escape-speed closed-form reference (stdlib only).

SI units: kilogram (kg), metre (m), metre per second (m/s). The gravitational
constant is reused from ``exam_science_common.G_GRAV``.

Newton's point-mass force, field, and potential stay in
``newton_gravitation_reference``. Bound Kepler elements stay in
``kepler_orbit_reference``. The exam solver ``planetary_escape_orbit`` calls
this module.

Sign conventions
----------------
- Central mass and radius are positive.
- Circular speed ``v = sqrt(G M / r)``.
- Escape speed ``v = sqrt(2 G M / r)``, which is ``sqrt(2)`` times the
  circular speed at the same radius.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import G_GRAV
from ssislib.vacuum_validation import _finite

__all__ = (
    "circular_orbit_speed",
    "escape_speed",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def circular_orbit_speed(
    central_mass_kg: float,
    radius_m: float,
    gravitational_constant: float = G_GRAV,
) -> float:
    """Return circular orbital speed ``sqrt(G M / r)`` [m/s]."""
    mass = _finite(central_mass_kg, "central_mass_kg", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    constant = _finite(gravitational_constant, "gravitational_constant", positive=True)
    return _finite_result(math.sqrt(constant * mass / radius), "circular_orbit_speed")


def escape_speed(
    central_mass_kg: float,
    radius_m: float,
    gravitational_constant: float = G_GRAV,
) -> float:
    """Return escape speed ``sqrt(2 G M / r)`` [m/s]."""
    circular = circular_orbit_speed(central_mass_kg, radius_m, gravitational_constant)
    return _finite_result(math.sqrt(2.0) * circular, "escape_speed")
