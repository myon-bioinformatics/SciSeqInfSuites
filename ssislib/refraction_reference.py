"""Independent Snell refraction closed-form reference (stdlib only).

Angles are radians. Refractive indices are dimensionless and positive.

The Fermat stationary-path sample stays in ``fermat_refraction_reference``.
Brewster and Fresnel coefficients stay in ``brewster_fresnel_optics``.
Seismic critical-angle travel times stay in ``seismic_two_layer_refraction``.
This module exposes the optical interface laws.

Sign conventions
----------------
- Incidence and refraction angles are measured from the normal and lie in
  ``[0, π/2)``.
- ``n1 sin θ1 = n2 sin θ2``.
- Critical angle exists only when ``n1 > n2``: ``θ_c = asin(n2 / n1)``.
- Total internal reflection is the incidence angle strictly above that
  critical angle. At the critical angle the transmitted ray grazes the
  interface and is not counted as total internal reflection.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "critical_angle",
    "is_total_internal_reflection",
    "snell_refracted_angle",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _angle(value: float, name: str) -> float:
    angle = _finite(value, name, nonnegative=True)
    if angle >= 0.5 * math.pi:
        raise ValueError(f"{name} must be less than pi/2")
    return angle


def snell_refracted_angle(
    n1: float,
    incidence_rad: float,
    n2: float,
) -> float:
    """Return the refracted angle from ``n1 sin θ1 = n2 sin θ2`` [rad]."""
    index1 = _finite(n1, "n1", positive=True)
    index2 = _finite(n2, "n2", positive=True)
    incidence = _angle(incidence_rad, "incidence_rad")
    sine = index1 * math.sin(incidence) / index2
    if sine > 1.0:
        raise ValueError("incidence exceeds the critical angle; no transmitted ray")
    if sine == 1.0:
        return 0.5 * math.pi
    return _finite_result(math.asin(sine), "snell_refracted_angle")


def critical_angle(n1: float, n2: float) -> float:
    """Return the critical angle ``asin(n2 / n1)`` [rad] for ``n1 > n2``."""
    index1 = _finite(n1, "n1", positive=True)
    index2 = _finite(n2, "n2", positive=True)
    if index1 <= index2:
        raise ValueError("critical angle requires n1 > n2")
    return _finite_result(math.asin(index2 / index1), "critical_angle")


def is_total_internal_reflection(n1: float, incidence_rad: float, n2: float) -> bool:
    """Return whether incidence is strictly past the critical angle."""
    index1 = _finite(n1, "n1", positive=True)
    index2 = _finite(n2, "n2", positive=True)
    incidence = _angle(incidence_rad, "incidence_rad")
    if index1 <= index2:
        return False
    return incidence > math.asin(index2 / index1)
