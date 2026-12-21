"""Independent one-dimensional Ising-chain closed-form reference (stdlib only).

SI units: joule (J), kelvin (K). Boltzmann's constant is reused from
``kinetic_theory_reference.K_BOLTZMANN``.

The formulas are the thermodynamic-limit free energy and energy per spin of
the periodic chain ``H = −J Σ s_i s_{i+1}`` in zero field. Finite-chain
enumeration is not included.

Sign conventions
----------------
- Coupling ``J`` is signed. Positive ``J`` is ferromagnetic.
- Free energy per spin ``f = −k_B T ln(2 cosh(J / k_B T))``.
  The logarithm uses ``|x| + log1p(exp(−2 |x|))`` so a finite free energy
  is returned when ``cosh`` itself overflows.
- Energy per spin ``u = −J tanh(J / k_B T)``.
"""

from __future__ import annotations

import math

from ssislib.kinetic_theory_reference import K_BOLTZMANN
from ssislib.vacuum_validation import _finite

__all__ = (
    "ising_chain_energy_per_spin",
    "ising_chain_free_energy_per_spin",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def ising_chain_free_energy_per_spin(coupling_j: float, temperature_k: float) -> float:
    """Return 1D Ising free energy per spin [J] in the thermodynamic limit."""
    coupling = _finite(coupling_j, "coupling_j")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    reduced = abs(coupling / (K_BOLTZMANN * temperature))
    log_two_cosh = reduced + math.log1p(math.exp(-2.0 * reduced))
    free_energy = -K_BOLTZMANN * temperature * log_two_cosh
    return _finite_result(free_energy, "ising_chain_free_energy_per_spin")


def ising_chain_energy_per_spin(coupling_j: float, temperature_k: float) -> float:
    """Return 1D Ising energy per spin ``−J tanh(J / k_B T)`` [J]."""
    coupling = _finite(coupling_j, "coupling_j")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    reduced = coupling / (K_BOLTZMANN * temperature)
    energy = -coupling * math.tanh(reduced)
    return _finite_result(energy, "ising_chain_energy_per_spin")
