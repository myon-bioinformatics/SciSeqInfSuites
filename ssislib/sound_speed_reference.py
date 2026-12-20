"""Independent ideal-gas sound-speed closed-form reference (stdlib only).

SI units: kelvin (K), kilogram per mole (kg/mol), pascal (Pa), kilogram per
cubic metre (kg/m³), metre per second (m/s). The gas constant ``R`` is reused
from ``exam_science_common.R_GAS``.

``γ > 1`` is required. Acoustic pipes and Doppler modules keep taking sound
speed as an input and are not changed here.

Equivalent forms
----------------
- ``c = sqrt(γ R T / M)`` with molar mass ``M`` in kg/mol.
- ``c = sqrt(γ P / ρ)``.

These agree when the ideal-gas density is ``ρ = P M / (R T)``.
Sound speed is a positive wave speed; it has no signed direction in this
module.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite

__all__ = (
    "ideal_gas_mass_density",
    "sound_speed_from_density",
    "sound_speed_from_molar_mass",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _gamma(value: float) -> float:
    gamma = _finite(value, "gamma")
    if gamma <= 1.0:
        raise ValueError("gamma must be greater than 1")
    return gamma


def sound_speed_from_molar_mass(
    gamma: float,
    temperature_k: float,
    molar_mass_kg_per_mol: float,
) -> float:
    """Return ideal-gas sound speed ``c = sqrt(γ R T / M)`` [m/s]."""
    gamma_value = _gamma(gamma)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    molar_mass = _finite(molar_mass_kg_per_mol, "molar_mass_kg_per_mol", positive=True)
    speed = math.sqrt(gamma_value * R_GAS * temperature / molar_mass)
    return _finite_result(speed, "sound_speed_from_molar_mass")


def sound_speed_from_density(
    gamma: float,
    pressure_pa: float,
    density_kg_m3: float,
) -> float:
    """Return ideal-gas sound speed ``c = sqrt(γ P / ρ)`` [m/s]."""
    gamma_value = _gamma(gamma)
    pressure = _finite(pressure_pa, "pressure_pa", positive=True)
    density = _finite(density_kg_m3, "density_kg_m3", positive=True)
    speed = math.sqrt(gamma_value * pressure / density)
    return _finite_result(speed, "sound_speed_from_density")


def ideal_gas_mass_density(
    pressure_pa: float,
    molar_mass_kg_per_mol: float,
    temperature_k: float,
) -> float:
    """Return ideal-gas mass density ``ρ = P M / (R T)`` [kg/m³]."""
    pressure = _finite(pressure_pa, "pressure_pa", positive=True)
    molar_mass = _finite(molar_mass_kg_per_mol, "molar_mass_kg_per_mol", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    density = pressure * molar_mass / (R_GAS * temperature)
    return _finite_result(density, "ideal_gas_mass_density")
