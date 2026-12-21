"""Independent Young's-modulus closed-form reference (stdlib only).

SI units: newton (N), square metre (m²), metre (m), pascal (Pa), joule (J),
joule per cubic metre (J/m³). Engineering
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
- Axial strain energy ``U = (1/2) F ΔL`` [J]. For a linearly elastic bar this
  equals ``(1/2) σ ε`` times the volume.
- Strain-energy density ``u = (1/2) σ ε = σ² / (2 E) = (1/2) E ε²`` [J/m³].
"""

from __future__ import annotations

import math

from ssislib.poisson_ratio_reference import engineering_strain
from ssislib.vacuum_validation import _finite

__all__ = (
    "axial_extension",
    "axial_strain_energy",
    "engineering_stress",
    "strain_energy_density_from_strain",
    "strain_energy_density_from_stress",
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


def axial_strain_energy(force_n: float, extension_m: float) -> float:
    """Return axial strain energy ``U = (1/2) F ΔL`` [J]."""
    force = _finite(force_n, "force_n")
    extension = _finite(extension_m, "extension_m")
    return _finite_result(0.5 * force * extension, "axial_strain_energy")


def strain_energy_density_from_stress(stress_pa: float, young_modulus_pa: float) -> float:
    """Return strain-energy density ``u = σ² / (2 E)`` [J/m³]."""
    stress = _finite(stress_pa, "stress_pa")
    modulus = _finite(young_modulus_pa, "young_modulus_pa", positive=True)
    return _finite_result(0.5 * stress * stress / modulus, "strain_energy_density_from_stress")


def strain_energy_density_from_strain(young_modulus_pa: float, strain: float) -> float:
    """Return strain-energy density ``u = (1/2) E ε²`` [J/m³]."""
    modulus = _finite(young_modulus_pa, "young_modulus_pa", positive=True)
    strain_value = _finite(strain, "strain")
    return _finite_result(0.5 * modulus * strain_value * strain_value, "strain_energy_density_from_strain")
