"""Independent Fermi-Dirac and Bose-Einstein occupation closed forms (stdlib only).

SI units: joule (J), kelvin (K). Boltzmann's constant is reused from
``kinetic_theory_reference.K_BOLTZMANN``.

The exam solver ``fermi_dirac_occupation`` accepts electronvolts and calls
this module after converting with ``E_CHARGE``.

Sign conventions
----------------
- Temperature is positive. Energy and chemical potential are signed.
- Fermi-Dirac occupation is ``1 / (1 + exp((E − μ) / k_B T))``.
- When ``|(E − μ) / k_B T| > 500``, the occupation is 0 or 1, matching the
  previous exam solver.
- Bose-Einstein occupation is ``1 / (exp((E − μ) / k_B T) − 1)`` and requires
  ``E > μ``.
"""

from __future__ import annotations

import math

from ssislib.kinetic_theory_reference import K_BOLTZMANN
from ssislib.vacuum_validation import _finite

__all__ = (
    "bose_einstein_occupation",
    "fermi_dirac_occupation_probability",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _reduced_energy(
    energy_j: float,
    chemical_potential_j: float,
    temperature_k: float,
) -> float:
    energy = _finite(energy_j, "energy_j")
    chemical = _finite(chemical_potential_j, "chemical_potential_j")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    return (energy - chemical) / (K_BOLTZMANN * temperature)


def fermi_dirac_occupation_probability(
    energy_j: float,
    chemical_potential_j: float,
    temperature_k: float,
) -> float:
    """Return Fermi-Dirac occupation ``1 / (1 + exp((E − μ) / k_B T))``."""
    reduced = _reduced_energy(energy_j, chemical_potential_j, temperature_k)
    if reduced > 500.0:
        return 0.0
    if reduced < -500.0:
        return 1.0
    return _finite_result(1.0 / (1.0 + math.exp(reduced)), "fermi_dirac_occupation_probability")


def bose_einstein_occupation(
    energy_j: float,
    chemical_potential_j: float,
    temperature_k: float,
) -> float:
    """Return Bose-Einstein occupation ``1 / (exp((E − μ) / k_B T) − 1)``."""
    reduced = _reduced_energy(energy_j, chemical_potential_j, temperature_k)
    if reduced <= 0.0:
        raise ValueError("energy_j must be greater than chemical_potential_j")
    if reduced > 745.0:
        return 0.0
    return _finite_result(1.0 / math.expm1(reduced), "bose_einstein_occupation")
