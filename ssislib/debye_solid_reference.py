"""Independent low-temperature Debye-solid closed-form reference (stdlib only).

SI units: mole (mol), kelvin (K), joule (J), joule per kelvin (J/K). The gas
constant is reused from ``exam_science_common.R_GAS``.

Einstein-solid energy stays in ``einstein_solid_reference``. The full Debye
integral is not a closed form. This module exposes the low-temperature
``T³`` heat capacity and the thermal energy obtained by integrating it from
absolute zero. Zero-point energy is not included.

Sign conventions
----------------
- Moles, temperature, and Debye temperature are positive.
- Heat capacity ``C_V = (12/5) π^4 n R (T / θ_D)^3``.
- Thermal energy ``U = (3/5) π^4 n R T^4 / θ_D^3``.
- These closed forms are the ``T ≪ θ_D`` limit.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite

__all__ = (
    "debye_low_temperature_energy",
    "debye_low_temperature_heat_capacity",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def debye_low_temperature_heat_capacity(
    moles: float,
    temperature_k: float,
    debye_temperature_k: float,
) -> float:
    """Return low-temperature Debye heat capacity [J/K]."""
    n_mol = _finite(moles, "moles", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    debye = _finite(debye_temperature_k, "debye_temperature_k", positive=True)
    capacity = (12.0 / 5.0) * (math.pi ** 4) * n_mol * R_GAS * (temperature / debye) ** 3
    return _finite_result(capacity, "debye_low_temperature_heat_capacity")


def debye_low_temperature_energy(
    moles: float,
    temperature_k: float,
    debye_temperature_k: float,
) -> float:
    """Return low-temperature Debye thermal energy [J]."""
    n_mol = _finite(moles, "moles", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    debye = _finite(debye_temperature_k, "debye_temperature_k", positive=True)
    energy = (3.0 / 5.0) * (math.pi ** 4) * n_mol * R_GAS * (temperature ** 4) / (debye ** 3)
    return _finite_result(energy, "debye_low_temperature_energy")
