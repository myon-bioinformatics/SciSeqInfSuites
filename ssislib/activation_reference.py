"""Independent Arrhenius activation closed-form reference (stdlib only).

SI units: joule per mole (J/mol), kelvin (K), reciprocal second or the unit
of the pre-exponential factor. The gas constant is reused from
``exam_science_common.R_GAS``.

The exam solver ``arrhenius_kinetics`` recovers the activation energy from
two measured rates and calls this module.

Sign conventions
----------------
- Temperature is positive. The two temperatures used to recover ``E_a`` differ.
- Rate ``k = A exp(−E_a / R T)``.
- Activation energy from two rates:
  ``E_a = R ln(k2 / k1) / (1/T1 − 1/T2)``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite

__all__ = (
    "arrhenius_activation_energy",
    "arrhenius_pre_exponential",
    "arrhenius_rate_constant",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def arrhenius_rate_constant(
    pre_exponential: float,
    activation_energy_j_per_mol: float,
    temperature_k: float,
) -> float:
    """Return the Arrhenius rate ``A exp(−E_a / R T)``."""
    prefactor = _finite(pre_exponential, "pre_exponential", positive=True)
    activation = _finite(activation_energy_j_per_mol, "activation_energy_j_per_mol")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    rate = prefactor * math.exp(-activation / (R_GAS * temperature))
    return _finite_result(rate, "arrhenius_rate_constant")


def arrhenius_activation_energy(
    rate1: float,
    temperature1_k: float,
    rate2: float,
    temperature2_k: float,
) -> float:
    """Return activation energy [J/mol] from two rates at different temperatures."""
    rate_1 = _finite(rate1, "rate1", positive=True)
    temperature_1 = _finite(temperature1_k, "temperature1_k", positive=True)
    rate_2 = _finite(rate2, "rate2", positive=True)
    temperature_2 = _finite(temperature2_k, "temperature2_k", positive=True)
    if temperature_1 == temperature_2:
        raise ValueError("temperature1_k and temperature2_k must differ")
    activation = (R_GAS * math.log(rate_2 / rate_1)) / (1.0 / temperature_1 - 1.0 / temperature_2)
    return _finite_result(activation, "arrhenius_activation_energy")


def arrhenius_pre_exponential(
    rate: float,
    activation_energy_j_per_mol: float,
    temperature_k: float,
) -> float:
    """Return the pre-exponential factor ``k exp(E_a / R T)``."""
    rate_value = _finite(rate, "rate", positive=True)
    activation = _finite(activation_energy_j_per_mol, "activation_energy_j_per_mol")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    prefactor = rate_value * math.exp(activation / (R_GAS * temperature))
    return _finite_result(prefactor, "arrhenius_pre_exponential")
