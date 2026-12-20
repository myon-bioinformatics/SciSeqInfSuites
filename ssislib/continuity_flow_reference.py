"""Independent incompressible continuity closed-form reference (stdlib only).

SI units: square metre (m²), metre per second (m/s), cubic metre per second
(m³/s).

Radial-gap continuity for outflow under a pad stays in
``bernoulli_potential_flow_reference.radial_gap_speed``. This module is the
two-station duct identity ``A1 v1 = A2 v2`` and does not change that helper.

Sign conventions
----------------
- Cross-sectional areas are positive.
- Speeds are signed. Positive speed is flow in the chosen station-positive
  direction. Reverse flow is a negative speed.
- Volume flow ``Q = A v`` is therefore signed with the speed.
- The missing speed at station 2 is ``v2 = A1 v1 / A2``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "continuity_missing_speed",
    "volume_flow_rate",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def volume_flow_rate(area_m2: float, speed_mps: float) -> float:
    """Return signed volume flow ``Q = A v`` [m³/s]."""
    area = _finite(area_m2, "area_m2", positive=True)
    speed = _finite(speed_mps, "speed_mps")
    return _finite_result(area * speed, "volume_flow_rate")


def continuity_missing_speed(
    known_area_m2: float,
    known_speed_mps: float,
    missing_area_m2: float,
) -> float:
    """Return the missing incompressible speed from ``A1 v1 = A2 v2`` [m/s]."""
    area_known = _finite(known_area_m2, "known_area_m2", positive=True)
    speed_known = _finite(known_speed_mps, "known_speed_mps")
    area_missing = _finite(missing_area_m2, "missing_area_m2", positive=True)
    speed_missing = area_known * speed_known / area_missing
    return _finite_result(speed_missing, "continuity_missing_speed")
