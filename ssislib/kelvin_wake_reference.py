"""Deep-water Kelvin wake closed forms (stdlib only).

A point disturbance moving at constant speed U on deep water leaves a
transverse wave whose phase speed equals U. With the deep-water gravity
dispersion c = sqrt(g / k) and k = 2 pi / lambda, that wavelength is

    lambda = 2 pi U^2 / g

Doubling U quadruples lambda. The ideal Kelvin wake is bounded by the
half-angle

    theta = arcsin(1/3)

about 19.47 degrees, independent of U. This module does not integrate a
free surface, a hull, or a finite depth. Aoi owns the identity checks.
No animation.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite

__all__ = (
    "deep_water_transverse_wavelength",
    "kelvin_wake_facts",
    "kelvin_wake_half_angle",
)

# The printed wake table 23.1 m, 41.0 m, 64.0 m matches g = 9.81 m/s^2.
PRINTED_GRAVITY_MPS2 = 9.81


def deep_water_transverse_wavelength(speed_mps, *, gravity_mps2=STANDARD_GRAVITY_MPS2) -> float:
    """Return lambda = 2 pi U^2 / g for the transverse deep-water wave."""
    speed = _finite(speed_mps, "speed_mps", positive=True)
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    return (2.0 * math.pi * speed * speed) / gravity


def kelvin_wake_half_angle() -> float:
    """Return the Kelvin half-angle arcsin(1/3), in radians."""
    return math.asin(1.0 / 3.0)


def kelvin_wake_facts() -> dict[str, str | float | bool]:
    """Return labels for the Kelvin wake closed forms."""
    angle = kelvin_wake_half_angle()
    return {
        "kind": "kelvin-wake",
        "transverse_wavelength": "lambda = 2 pi U^2 / g",
        "half_angle": "theta = arcsin(1/3)",
        "half_angle_rad": angle,
        "half_angle_deg": math.degrees(angle),
        "printed_gravity_mps2": PRINTED_GRAVITY_MPS2,
        "aoi_owns_identity_checks": True,
        "ssis_exposes_closed_form": True,
    }
