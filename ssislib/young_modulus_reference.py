"""Independent Young's-modulus closed-form reference (stdlib only).

SI units: newton (N), square metre (m²), metre (m), pascal (Pa). Engineering
strain reuses ``poisson_ratio_reference.engineering_strain``. The Poisson-ratio
module is not changed.

Sign conventions
----------------
- Engineering stress ``σ = F / A``. Positive force is tension, negative force
  is compression. Area is positive.
- Engineering strain ``ε = ΔL / L0`` from the Poisson-ratio helper. Positive
  strain is extension.
- Young's modulus ``E = σ / ε`` for nonzero strain. A linear-elastic specimen
  returns a positive ``E``.
- Axial extension ``ΔL = F L / (A E)``. Positive force lengthens the bar.
"""

from __future__ import annotations

import math

from ssislib.poisson_ratio_reference import engineering_strain
from ssislib.vacuum_validation import _finite

__all__ = (
    "axial_extension",
    "engineering_stress",
    "young_modulus",
    "young_modulus_from_extension",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def engineering_stress(force_n: float, area_m2: float) -> float:
    """Return engineering stress ``σ = F / A`` [Pa], signed with the force."""
    force = _finite(force_n, "force_n")
    area = _finite(area_m2, "area_m2", positive=True)
    return _finite_result(force / area, "engineering_stress")


def young_modulus(stress_pa: float, strain: float) -> float:
    """Return Young's modulus ``E = σ / ε`` [Pa] for nonzero strain."""
    stress = _finite(stress_pa, "stress_pa")
    strain_value = _finite(strain, "strain")
    if strain_value == 0.0:
        raise ValueError("strain must be nonzero")
    modulus = stress / strain_value
    return _finite_result(modulus, "young_modulus")


def young_modulus_from_extension(
    force_n: float,
    area_m2: float,
    length_change_m: float,
    original_length_m: float,
) -> float:
    """Return ``E = σ / ε`` using engineering stress and reused engineering strain."""
    stress = engineering_stress(force_n, area_m2)
    strain = engineering_strain(length_change_m, original_length_m)
    return young_modulus(stress, strain)


def axial_extension(
    force_n: float,
    length_m: float,
    area_m2: float,
    young_modulus_pa: float,
) -> float:
    """Return axial extension ``ΔL = F L / (A E)`` [m], signed with the force."""
    force = _finite(force_n, "force_n")
    length = _finite(length_m, "length_m", positive=True)
    area = _finite(area_m2, "area_m2", positive=True)
    modulus = _finite(young_modulus_pa, "young_modulus_pa", positive=True)
    return _finite_result(force * length / (area * modulus), "axial_extension")
