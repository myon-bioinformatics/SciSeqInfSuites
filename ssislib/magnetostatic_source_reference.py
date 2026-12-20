"""Independent magnetostatic source closed-form reference (stdlib only).

SI units: ampere (A), metre (m), tesla (T). Vacuum permeability μ₀ is reused
from ``maxwell_vacuum_reference.MU_0``.

This module does not compute solenoid inductance (already in
``faraday_induction_reference.solenoid_inductance``) and does not compute the
Helmholtz-coil field (already in ``helmholtz_coil_field``). No field solver.

Sign conventions
----------------
- Infinite straight wire: ``B = μ₀ I / (2 π r)``. Positive current gives
  positive azimuthal B by the right-hand rule about the current direction.
  The returned value is this signed field; the radius is the positive
  perpendicular distance from the wire.
- Long solenoid interior: ``B = μ₀ n I`` with ``n`` turns per metre. Positive
  current gives positive B along the solenoid axis in the right-hand sense
  of the winding.
- Circular loop axis: ``B = μ₀ I R² / (2 (R² + z²)^(3/2))``. At the centre
  this is ``μ₀ I / (2 R)``. Positive current gives positive B along the
  right-hand axis. The axial coordinate ``z`` may be signed.
"""

from __future__ import annotations

import math

from ssislib.maxwell_vacuum_reference import MU_0
from ssislib.vacuum_validation import _finite

__all__ = (
    "circular_loop_axis_field",
    "circular_loop_center_field",
    "infinite_straight_wire_field",
    "long_solenoid_interior_field",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def infinite_straight_wire_field(
    current_a: float,
    radius_m: float,
    mu0: float = MU_0,
) -> float:
    """Return the signed infinite-wire field ``B = μ₀ I / (2 π r)`` [T]."""
    current = _finite(current_a, "current_a")
    radius = _finite(radius_m, "radius_m", positive=True)
    mu = _finite(mu0, "mu0", positive=True)
    field = mu * current / (2.0 * math.pi * radius)
    return _finite_result(field, "infinite_straight_wire_field")


def long_solenoid_interior_field(
    turns_per_m: float,
    current_a: float,
    mu0: float = MU_0,
) -> float:
    """Return the signed long-solenoid interior field ``B = μ₀ n I`` [T]."""
    density = _finite(turns_per_m, "turns_per_m", positive=True)
    current = _finite(current_a, "current_a")
    mu = _finite(mu0, "mu0", positive=True)
    field = mu * density * current
    return _finite_result(field, "long_solenoid_interior_field")


def circular_loop_axis_field(
    current_a: float,
    radius_m: float,
    axial_m: float,
    mu0: float = MU_0,
) -> float:
    """Return the circular-loop axis field [T]."""
    current = _finite(current_a, "current_a")
    radius = _finite(radius_m, "radius_m", positive=True)
    axial = _finite(axial_m, "axial_m")
    mu = _finite(mu0, "mu0", positive=True)
    field = mu * current * radius * radius / (
        2.0 * (radius * radius + axial * axial) ** 1.5
    )
    return _finite_result(field, "circular_loop_axis_field")


def circular_loop_center_field(
    current_a: float,
    radius_m: float,
    mu0: float = MU_0,
) -> float:
    """Return the loop-centre field ``B = μ₀ I / (2 R)`` [T]."""
    return circular_loop_axis_field(current_a, radius_m, 0.0, mu0=mu0)
