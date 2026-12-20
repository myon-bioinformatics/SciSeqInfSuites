"""Independent incompressible hydrostatic-pressure closed-form reference (stdlib only).

SI units: pascal (Pa), kilogram per cubic metre (kg/m³), metre (m), metre per
second squared (m/s²). Standard gravity is reused from
``archimedes_buoyancy_reference.STANDARD_GRAVITY_MPS2`` (``9.80665``).

The isothermal barometric atmosphere stays in
``atmospheric_profile_reference`` and
``exam_science_catalog.hydrostatic_barometric_atmosphere``. This module is
the incompressible column ``p = p0 + ρ g h`` and does not replace that
atmosphere.

Sign conventions
----------------
- Depth ``h`` is nonnegative and measured downward from the free surface
  where the pressure is ``p0``.
- Pressure increases with depth: ``p ≥ p0`` when ``h ≥ 0``.
- Density and gravity are positive. Surface pressure ``p0`` is finite and
  may be gauge or absolute, as supplied by the caller.
"""

from __future__ import annotations

import math

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite

__all__ = (
    "STANDARD_GRAVITY_MPS2",
    "hydrostatic_pressure",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def hydrostatic_pressure(
    surface_pressure_pa: float,
    density_kg_m3: float,
    depth_m: float,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return incompressible pressure ``p = p0 + ρ g h`` [Pa]."""
    surface = _finite(surface_pressure_pa, "surface_pressure_pa")
    density = _finite(density_kg_m3, "density_kg_m3", positive=True)
    depth = _finite(depth_m, "depth_m", nonnegative=True)
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    pressure = surface + density * gravity * depth
    return _finite_result(pressure, "hydrostatic_pressure")
