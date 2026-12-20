"""Independent thin-lens maker closed-form reference (stdlib only).

SI units: metre (m) for radii and focal length, inverse metre (1/m) for
lens power. Relative refractive index is dimensionless.

Thin-lens imaging, once a focal length is known, stays in the frozen exam
catalog ``thin_lens_optics``. This module computes the focal length from
surface radii and does not change that imaging function.

Cartesian sign convention
-------------------------
- Incident light travels in the ``+z`` direction, from left to right.
- ``R1`` is the radius of the first surface (the surface light meets first).
  ``R2`` is the radius of the second surface.
- A radius is positive when the centre of curvature of that surface lies to
  the right of the surface. A biconvex lens therefore has ``R1 > 0`` and
  ``R2 < 0``.
- A planar surface is an infinite radius; its curvature ``1/R`` is zero.
  Zero radius is rejected.
- Relative index ``n`` is the lens index divided by the surrounding index
  and must be positive and different from 1.
- Lensmaker equation: ``1/f = (n − 1) (1/R1 − 1/R2)``.
- Focal length ``f > 0`` is a converging lens in this convention. Power is
  ``1/f``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "lensmaker_focal_length",
    "lensmaker_power",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _curvature(radius_m: float, name: str) -> float:
    if type(radius_m) not in (int, float):
        raise ValueError(f"{name} must be a finite number or infinite")
    if math.isinf(radius_m):
        return 0.0
    radius = _finite(radius_m, name)
    if radius == 0.0:
        raise ValueError(f"{name} must be nonzero")
    return 1.0 / radius


def _relative_index(value: float) -> float:
    index = _finite(value, "relative_index")
    if index <= 0.0:
        raise ValueError("relative_index must be positive")
    if index == 1.0:
        raise ValueError("relative_index must differ from 1")
    return index


def lensmaker_power(
    relative_index: float,
    radius1_m: float,
    radius2_m: float,
) -> float:
    """Return thin-lens power ``1/f = (n − 1) (1/R1 − 1/R2)`` [1/m]."""
    index = _relative_index(relative_index)
    curvature1 = _curvature(radius1_m, "radius1_m")
    curvature2 = _curvature(radius2_m, "radius2_m")
    power = (index - 1.0) * (curvature1 - curvature2)
    if power == 0.0:
        raise ValueError("lens power must be nonzero")
    return _finite_result(power, "lensmaker_power")


def lensmaker_focal_length(
    relative_index: float,
    radius1_m: float,
    radius2_m: float,
) -> float:
    """Return thin-lens focal length from the lensmaker power [m]."""
    power = lensmaker_power(relative_index, radius1_m, radius2_m)
    return _finite_result(1.0 / power, "lensmaker_focal_length")
