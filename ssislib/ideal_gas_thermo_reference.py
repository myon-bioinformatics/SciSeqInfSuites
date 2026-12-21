"""Independent ideal-gas thermodynamic closed-form reference (stdlib only).

SI units: pascal (Pa), cubic metre (m³), mole (mol), kelvin (K), joule (J).
The gas constant ``R`` is reused from ``exam_science_common.R_GAS``.

This module does not compute Carnot or Otto efficiencies (those live in
``thermal_reference`` and the exam catalog) and does not duplicate the van
der Waals equation.

Sign conventions and first-law convention
----------------------------------------
- Ideal-gas law: ``P V = n R T`` with ``P > 0``, ``V > 0``, ``n > 0``, ``T > 0``.
- First law: ``ΔU = Q − W``, where ``W`` is work done **by** the system and
  ``Q`` is heat absorbed **by** the system.
- Reversible isothermal ideal gas: ``ΔU = 0``,
  ``W = n R T ln(V2 / V1)``, ``Q = W``. Expansion (``V2 > V1``) does positive
  work by the system.
- Reversible adiabatic ideal gas: ``Q = 0``, ``T V^(γ−1)`` constant,
  ``P V^γ`` constant, ``γ > 1``. Work follows from the first law:
  ``W = −ΔU``. Internal energy uses the ideal-gas heat capacity
  ``C_V = R / (γ − 1)``, so ``ΔU = n C_V (T2 − T1)``.
- Mayer: ``C_P − C_V = R`` with molar capacities. Equipartition internal
  energy is ``U = (f/2) n R T`` for ``f`` degrees of freedom.
- Constant heat capacity: ``Q = n C ΔT`` [J]. Isochoric work by the system
  is 0, so ``Q = ΔU``. Isobaric work by the system is ``W = P ΔV``.
- Enthalpy ``H = U + P V`` [J].
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite

__all__ = (
    "adiabatic_pressure",
    "adiabatic_temperature",
    "first_law_internal_energy_change",
    "ideal_gas_enthalpy",
    "ideal_gas_heat_capacity_energy",
    "ideal_gas_internal_energy",
    "ideal_gas_molar_cp",
    "ideal_gas_molar_cv",
    "ideal_gas_moles",
    "ideal_gas_pressure",
    "ideal_gas_temperature",
    "ideal_gas_volume",
    "isobaric_work_by_system",
    "mayer_cp_minus_cv",
    "reversible_adiabatic_ideal_gas",
    "reversible_isobaric_ideal_gas",
    "reversible_isochoric_ideal_gas",
    "reversible_isothermal_ideal_gas",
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


def ideal_gas_pressure(n_mol: float, temperature_k: float, volume_m3: float) -> float:
    """Return ideal-gas pressure ``P = n R T / V`` [Pa]."""
    n = _finite(n_mol, "n_mol", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    volume = _finite(volume_m3, "volume_m3", positive=True)
    return _finite_result(n * R_GAS * temperature / volume, "ideal_gas_pressure")


def ideal_gas_volume(n_mol: float, temperature_k: float, pressure_pa: float) -> float:
    """Return ideal-gas volume ``V = n R T / P`` [m³]."""
    n = _finite(n_mol, "n_mol", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    pressure = _finite(pressure_pa, "pressure_pa", positive=True)
    return _finite_result(n * R_GAS * temperature / pressure, "ideal_gas_volume")


def ideal_gas_moles(pressure_pa: float, volume_m3: float, temperature_k: float) -> float:
    """Return ideal-gas amount ``n = P V / (R T)`` [mol]."""
    pressure = _finite(pressure_pa, "pressure_pa", positive=True)
    volume = _finite(volume_m3, "volume_m3", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    return _finite_result(pressure * volume / (R_GAS * temperature), "ideal_gas_moles")


def ideal_gas_temperature(pressure_pa: float, volume_m3: float, n_mol: float) -> float:
    """Return ideal-gas temperature ``T = P V / (n R)`` [K]."""
    pressure = _finite(pressure_pa, "pressure_pa", positive=True)
    volume = _finite(volume_m3, "volume_m3", positive=True)
    n = _finite(n_mol, "n_mol", positive=True)
    return _finite_result(pressure * volume / (n * R_GAS), "ideal_gas_temperature")


def first_law_internal_energy_change(heat_j: float, work_by_system_j: float) -> float:
    """Return ``ΔU = Q − W`` [J], with ``W`` the work done by the system."""
    heat = _finite(heat_j, "heat_j")
    work = _finite(work_by_system_j, "work_by_system_j")
    return _finite_result(heat - work, "first_law_internal_energy_change")


def reversible_isothermal_ideal_gas(
    n_mol: float,
    temperature_k: float,
    volume1_m3: float,
    volume2_m3: float,
) -> dict[str, float]:
    """Return reversible isothermal ideal-gas ``ΔU``, ``W``, and ``Q`` [J]."""
    n = _finite(n_mol, "n_mol", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    volume1 = _finite(volume1_m3, "volume1_m3", positive=True)
    volume2 = _finite(volume2_m3, "volume2_m3", positive=True)
    work = n * R_GAS * temperature * math.log(volume2 / volume1)
    work = _finite_result(work, "work_by_system_j")
    return {
        "delta_u_j": 0.0,
        "work_by_system_j": work,
        "heat_j": work,
    }


def adiabatic_temperature(
    temperature1_k: float,
    volume1_m3: float,
    volume2_m3: float,
    gamma: float,
) -> float:
    """Return ``T2`` from ``T V^(γ−1)`` constant for a reversible adiabatic ideal gas."""
    temperature1 = _finite(temperature1_k, "temperature1_k", positive=True)
    volume1 = _finite(volume1_m3, "volume1_m3", positive=True)
    volume2 = _finite(volume2_m3, "volume2_m3", positive=True)
    gamma_value = _gamma(gamma)
    temperature2 = temperature1 * (volume1 / volume2) ** (gamma_value - 1.0)
    return _finite_result(temperature2, "adiabatic_temperature")


def adiabatic_pressure(
    pressure1_pa: float,
    volume1_m3: float,
    volume2_m3: float,
    gamma: float,
) -> float:
    """Return ``P2`` from ``P V^γ`` constant for a reversible adiabatic ideal gas."""
    pressure1 = _finite(pressure1_pa, "pressure1_pa", positive=True)
    volume1 = _finite(volume1_m3, "volume1_m3", positive=True)
    volume2 = _finite(volume2_m3, "volume2_m3", positive=True)
    gamma_value = _gamma(gamma)
    pressure2 = pressure1 * (volume1 / volume2) ** gamma_value
    return _finite_result(pressure2, "adiabatic_pressure")


def reversible_adiabatic_ideal_gas(
    n_mol: float,
    temperature1_k: float,
    volume1_m3: float,
    volume2_m3: float,
    gamma: float,
) -> dict[str, float]:
    """Return reversible adiabatic ideal-gas state change, work, and heat.

    ``Q = 0``. ``ΔU = n C_V (T2 − T1)`` with ``C_V = R / (γ − 1)``.
    ``W = −ΔU`` from the first-law convention ``ΔU = Q − W``.
    """
    n = _finite(n_mol, "n_mol", positive=True)
    temperature1 = _finite(temperature1_k, "temperature1_k", positive=True)
    volume1 = _finite(volume1_m3, "volume1_m3", positive=True)
    volume2 = _finite(volume2_m3, "volume2_m3", positive=True)
    gamma_value = _gamma(gamma)
    temperature2 = adiabatic_temperature(temperature1, volume1, volume2, gamma_value)
    pressure1 = ideal_gas_pressure(n, temperature1, volume1)
    pressure2 = adiabatic_pressure(pressure1, volume1, volume2, gamma_value)
    heat_capacity_v = ideal_gas_molar_cv(gamma_value)
    delta_u = n * heat_capacity_v * (temperature2 - temperature1)
    delta_u = _finite_result(delta_u, "delta_u_j")
    work = _finite_result(-delta_u, "work_by_system_j")
    return {
        "temperature2_k": temperature2,
        "pressure1_pa": pressure1,
        "pressure2_pa": pressure2,
        "delta_u_j": delta_u,
        "work_by_system_j": work,
        "heat_j": 0.0,
        "gamma": gamma_value,
    }


def ideal_gas_molar_cv(gamma: float) -> float:
    """Return molar ``C_V = R / (γ − 1)`` [J mol⁻¹ K⁻¹]."""
    gamma_value = _gamma(gamma)
    return _finite_result(R_GAS / (gamma_value - 1.0), "ideal_gas_molar_cv")


def ideal_gas_molar_cp(gamma: float) -> float:
    """Return molar ``C_P = γ R / (γ − 1)`` [J mol⁻¹ K⁻¹]."""
    gamma_value = _gamma(gamma)
    return _finite_result(gamma_value * R_GAS / (gamma_value - 1.0), "ideal_gas_molar_cp")


def mayer_cp_minus_cv(gamma: float) -> float:
    """Return Mayer's difference ``C_P − C_V`` [J mol⁻¹ K⁻¹], equal to ``R``."""
    return _finite_result(
        ideal_gas_molar_cp(gamma) - ideal_gas_molar_cv(gamma),
        "mayer_cp_minus_cv",
    )


def ideal_gas_internal_energy(
    n_mol: float,
    temperature_k: float,
    degrees_of_freedom: float,
) -> float:
    """Return equipartition internal energy ``U = (f/2) n R T`` [J]."""
    n = _finite(n_mol, "n_mol", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    degrees = _finite(degrees_of_freedom, "degrees_of_freedom", positive=True)
    energy = 0.5 * degrees * n * R_GAS * temperature
    return _finite_result(energy, "ideal_gas_internal_energy")


def ideal_gas_heat_capacity_energy(
    n_mol: float,
    molar_heat_capacity: float,
    delta_temperature_k: float,
) -> float:
    """Return heat ``Q = n C ΔT`` [J] for a constant molar heat capacity."""
    n = _finite(n_mol, "n_mol", positive=True)
    capacity = _finite(molar_heat_capacity, "molar_heat_capacity", positive=True)
    delta = _finite(delta_temperature_k, "delta_temperature_k")
    return _finite_result(n * capacity * delta, "ideal_gas_heat_capacity_energy")


def isobaric_work_by_system(pressure_pa: float, volume_change_m3: float) -> float:
    """Return isobaric work ``W = P ΔV`` [J] done by the system."""
    pressure = _finite(pressure_pa, "pressure_pa", positive=True)
    volume_change = _finite(volume_change_m3, "volume_change_m3")
    return _finite_result(pressure * volume_change, "isobaric_work_by_system")


def ideal_gas_enthalpy(
    internal_energy_j: float,
    pressure_pa: float,
    volume_m3: float,
) -> float:
    """Return enthalpy ``H = U + P V`` [J]."""
    energy = _finite(internal_energy_j, "internal_energy_j")
    pressure = _finite(pressure_pa, "pressure_pa", positive=True)
    volume = _finite(volume_m3, "volume_m3", positive=True)
    return _finite_result(energy + pressure * volume, "ideal_gas_enthalpy")


def reversible_isochoric_ideal_gas(
    n_mol: float,
    molar_cv: float,
    temperature1_k: float,
    temperature2_k: float,
) -> dict[str, float]:
    """Return isochoric ``ΔU``, ``W = 0``, and ``Q = n C_V ΔT`` [J]."""
    temperature1 = _finite(temperature1_k, "temperature1_k", positive=True)
    temperature2 = _finite(temperature2_k, "temperature2_k", positive=True)
    heat = ideal_gas_heat_capacity_energy(n_mol, molar_cv, temperature2 - temperature1)
    return {
        "delta_u_j": heat,
        "work_by_system_j": 0.0,
        "heat_j": heat,
    }


def reversible_isobaric_ideal_gas(
    n_mol: float,
    gamma: float,
    temperature1_k: float,
    temperature2_k: float,
) -> dict[str, float]:
    """Return isobaric ``ΔU``, ``W = n R ΔT``, and ``Q = n C_P ΔT`` [J]."""
    n = _finite(n_mol, "n_mol", positive=True)
    temperature1 = _finite(temperature1_k, "temperature1_k", positive=True)
    temperature2 = _finite(temperature2_k, "temperature2_k", positive=True)
    delta = temperature2 - temperature1
    heat = ideal_gas_heat_capacity_energy(n, ideal_gas_molar_cp(gamma), delta)
    work = _finite_result(n * R_GAS * delta, "work_by_system_j")
    delta_u = first_law_internal_energy_change(heat, work)
    return {
        "delta_u_j": delta_u,
        "work_by_system_j": work,
        "heat_j": heat,
    }
