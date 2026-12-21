"""Independent capillarity closed-form reference (stdlib only).

SI units: newton per metre (N/m), metre (m), pascal (Pa), kilogram per cubic
metre (kg/m³), radian (rad), joule (J). Standard gravity is reused from
``archimedes_buoyancy_reference.STANDARD_GRAVITY_MPS2``.

Gravity-capillary wave dispersion stays in the exam wave catalog. This
module exposes Young–Laplace pressure and Jurin rise.

Sign conventions
----------------
- Surface tension ``σ > 0`` and radius ``r > 0``.
- Spherical drop or bubble in a liquid: ``ΔP = 2 σ / r``.
- Soap bubble with two surfaces: ``ΔP = 4 σ / r``.
- Capillary rise ``h = 2 σ cos θ / (ρ g r)``. Contact angle ``θ`` is in
  ``[0, π]``. Rise is positive for wetting ``θ < π/2`` and negative for
  ``θ > π/2``.
- Surface energy ``U = σ A`` [J] for area ``A > 0``.
"""

from __future__ import annotations

import math

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite

__all__ = (
    "capillary_rise",
    "soap_bubble_pressure",
    "surface_energy",
    "young_laplace_sphere_pressure",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def young_laplace_sphere_pressure(surface_tension_n_m: float, radius_m: float) -> float:
    """Return spherical Young–Laplace pressure ``ΔP = 2 σ / r`` [Pa]."""
    tension = _finite(surface_tension_n_m, "surface_tension_n_m", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    return _finite_result(2.0 * tension / radius, "young_laplace_sphere_pressure")


def soap_bubble_pressure(surface_tension_n_m: float, radius_m: float) -> float:
    """Return soap-bubble pressure ``ΔP = 4 σ / r`` [Pa]."""
    tension = _finite(surface_tension_n_m, "surface_tension_n_m", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    return _finite_result(4.0 * tension / radius, "soap_bubble_pressure")


def capillary_rise(
    surface_tension_n_m: float,
    contact_angle_rad: float,
    density_kg_m3: float,
    radius_m: float,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return Jurin rise ``h = 2 σ cos θ / (ρ g r)`` [m]."""
    tension = _finite(surface_tension_n_m, "surface_tension_n_m", positive=True)
    angle = _finite(contact_angle_rad, "contact_angle_rad", nonnegative=True)
    if angle > math.pi:
        raise ValueError("contact_angle_rad must be <= pi")
    density = _finite(density_kg_m3, "density_kg_m3", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    rise = 2.0 * tension * math.cos(angle) / (density * gravity * radius)
    return _finite_result(rise, "capillary_rise")


def surface_energy(surface_tension_n_m: float, area_m2: float) -> float:
    """Return surface energy ``U = σ A`` [J]."""
    tension = _finite(surface_tension_n_m, "surface_tension_n_m", positive=True)
    area = _finite(area_m2, "area_m2", positive=True)
    return _finite_result(tension * area, "surface_energy")
