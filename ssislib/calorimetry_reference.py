"""Independent calorimetry closed-form reference (stdlib only).

SI units: kilogram (kg), joule per kilogram kelvin (J kg⁻¹ K⁻¹), kelvin (K),
joule (J).

Latent heat ``Q = m L`` stays in ``latent_heat_reference``. Two-body thermal
contact with conductance and entropy production stays in
``two_body_thermal_reference``. This module exposes the heat-capacity
relation and the adiabatic two-body equilibrium temperature.

Sign conventions
----------------
- Heat ``Q = m c ΔT`` carries the sign of ``ΔT = T_final − T_initial``.
  Warming absorbs heat; cooling releases heat.
- The mixture temperature is the heat-capacity-weighted mean. No heat leaves
  the pair.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "calorimetric_equilibrium_temperature",
    "heat_capacity_energy",
    "temperature_change_from_heat",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def heat_capacity_energy(
    mass_kg: float,
    specific_heat_j_per_kg_k: float,
    temperature_change_k: float,
) -> float:
    """Return heat ``Q = m c ΔT`` [J]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    specific_heat = _finite(specific_heat_j_per_kg_k, "specific_heat_j_per_kg_k", positive=True)
    delta_t = _finite(temperature_change_k, "temperature_change_k")
    return _finite_result(mass * specific_heat * delta_t, "heat_capacity_energy")


def temperature_change_from_heat(
    heat_j: float,
    mass_kg: float,
    specific_heat_j_per_kg_k: float,
) -> float:
    """Return ``ΔT = Q / (m c)`` [K]."""
    heat = _finite(heat_j, "heat_j")
    mass = _finite(mass_kg, "mass_kg", positive=True)
    specific_heat = _finite(specific_heat_j_per_kg_k, "specific_heat_j_per_kg_k", positive=True)
    return _finite_result(heat / (mass * specific_heat), "temperature_change_from_heat")


def calorimetric_equilibrium_temperature(
    mass1_kg: float,
    specific_heat1_j_per_kg_k: float,
    temperature1_k: float,
    mass2_kg: float,
    specific_heat2_j_per_kg_k: float,
    temperature2_k: float,
) -> float:
    """Return the adiabatic two-body equilibrium temperature [K]."""
    m1 = _finite(mass1_kg, "mass1_kg", positive=True)
    c1 = _finite(specific_heat1_j_per_kg_k, "specific_heat1_j_per_kg_k", positive=True)
    t1 = _finite(temperature1_k, "temperature1_k", positive=True)
    m2 = _finite(mass2_kg, "mass2_kg", positive=True)
    c2 = _finite(specific_heat2_j_per_kg_k, "specific_heat2_j_per_kg_k", positive=True)
    t2 = _finite(temperature2_k, "temperature2_k", positive=True)
    capacity1 = m1 * c1
    capacity2 = m2 * c2
    equilibrium = (capacity1 * t1 + capacity2 * t2) / (capacity1 + capacity2)
    return _finite_result(equilibrium, "calorimetric_equilibrium_temperature")
