"""Independent shear-modulus and bulk-modulus closed-form reference (stdlib only).

SI units: pascal (Pa), cubic metre (m³). Shear strain and volume strain are
dimensionless.

Young's modulus ``E = σ / ε`` stays in ``ssislib/young_modulus_reference.py``.
This module does not reimplement that axial definition.

Isotropic optional check
------------------------
If the caller supplies a Poisson ratio ``ν``, the isotropic relations
``E = 2 G (1 + ν)`` and ``E = 3 K (1 − 2 ν)`` recover a Young's modulus
for comparison. Those recovered values are checks. They do not replace
``young_modulus_reference`` as the owner of ``E``.

Sign conventions
----------------
- Shear modulus ``G = τ / γ`` for nonzero shear strain. A linear-elastic
  isotropic solid returns a positive ``G``.
- Bulk modulus ``K = −ΔP / (ΔV / V)`` for nonzero volume strain.
  Compression ``ΔV < 0`` with ``ΔP > 0`` gives positive ``K``.
- Volume strain is ``ΔV / V`` with original volume ``V > 0``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "bulk_modulus",
    "isotropic_young_from_bulk",
    "isotropic_young_from_shear",
    "shear_modulus",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def shear_modulus(shear_stress_pa: float, shear_strain: float) -> float:
    """Return shear modulus ``G = τ / γ`` [Pa] for nonzero shear strain."""
    stress = _finite(shear_stress_pa, "shear_stress_pa")
    strain = _finite(shear_strain, "shear_strain")
    if strain == 0.0:
        raise ValueError("shear_strain must be nonzero")
    modulus = stress / strain
    return _finite_result(modulus, "shear_modulus")


def bulk_modulus(
    pressure_change_pa: float,
    volume_change_m3: float,
    original_volume_m3: float,
) -> float:
    """Return bulk modulus ``K = −ΔP / (ΔV / V)`` [Pa] for nonzero volume strain."""
    pressure_change = _finite(pressure_change_pa, "pressure_change_pa")
    volume_change = _finite(volume_change_m3, "volume_change_m3")
    volume = _finite(original_volume_m3, "original_volume_m3", positive=True)
    strain = volume_change / volume
    if strain == 0.0:
        raise ValueError("volume strain must be nonzero")
    modulus = -pressure_change / strain
    return _finite_result(modulus, "bulk_modulus")


def isotropic_young_from_shear(shear_modulus_pa: float, poisson_ratio: float) -> float:
    """Return the isotropic check ``E = 2 G (1 + ν)`` [Pa]."""
    shear = _finite(shear_modulus_pa, "shear_modulus_pa", positive=True)
    nu = _finite(poisson_ratio, "poisson_ratio")
    if nu <= -1.0:
        raise ValueError("poisson_ratio must be greater than -1")
    young = 2.0 * shear * (1.0 + nu)
    return _finite_result(young, "isotropic_young_from_shear")


def isotropic_young_from_bulk(bulk_modulus_pa: float, poisson_ratio: float) -> float:
    """Return the isotropic check ``E = 3 K (1 − 2 ν)`` [Pa]."""
    bulk = _finite(bulk_modulus_pa, "bulk_modulus_pa", positive=True)
    nu = _finite(poisson_ratio, "poisson_ratio")
    if nu >= 0.5:
        raise ValueError("poisson_ratio must be less than 1/2")
    young = 3.0 * bulk * (1.0 - 2.0 * nu)
    return _finite_result(young, "isotropic_young_from_bulk")
