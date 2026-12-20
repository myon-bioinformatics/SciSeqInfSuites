"""Independent centripetal closed-form reference (stdlib only).

SI units: metre per second (m/s), metre (m), metre per second squared
(m/s²), kilogram (kg), newton (N), radian per second (rad/s).

Banked-curve design speed and conical-pendulum tension stay in the frozen
exam catalog. This module exposes the circular-motion identities and does
not redo those exam models.

Sign conventions
----------------
- Radius ``r > 0``.
- Speed ``v`` and angular speed ``ω`` may be signed; the squared identities
  use ``v²`` and ``ω²``.
- Acceleration ``a = v² / r = ω² r`` is nonnegative and directed toward the
  centre. This module returns the magnitude.
- Force ``F = m v² / r`` is the positive magnitude of the required inward
  force for ``m > 0``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "centripetal_acceleration",
    "centripetal_acceleration_from_omega",
    "centripetal_force",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def centripetal_acceleration(speed_mps: float, radius_m: float) -> float:
    """Return centripetal acceleration magnitude ``a = v² / r`` [m/s²]."""
    speed = _finite(speed_mps, "speed_mps")
    radius = _finite(radius_m, "radius_m", positive=True)
    acceleration = speed * speed / radius
    return _finite_result(acceleration, "centripetal_acceleration")


def centripetal_force(mass_kg: float, speed_mps: float, radius_m: float) -> float:
    """Return centripetal force magnitude ``F = m v² / r`` [N]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    acceleration = centripetal_acceleration(speed_mps, radius_m)
    return _finite_result(mass * acceleration, "centripetal_force")


def centripetal_acceleration_from_omega(
    angular_speed_rad_s: float,
    radius_m: float,
) -> float:
    """Return centripetal acceleration magnitude ``a = ω² r`` [m/s²]."""
    omega = _finite(angular_speed_rad_s, "angular_speed_rad_s")
    radius = _finite(radius_m, "radius_m", positive=True)
    acceleration = omega * omega * radius
    return _finite_result(acceleration, "centripetal_acceleration_from_omega")
