"""Independent canonical-ensemble closed-form reference (stdlib only).

SI units: joule (J), kelvin (K), joule per kelvin (J/K). Boltzmann's constant
is reused from ``kinetic_theory_reference.K_BOLTZMANN``.

These identities are the analytic checks used on an energy landscape:
Boltzmann weights, a discrete partition function, mean energy, and the
Helmholtz and Gibbs free energies. Lennard-Jones, Morse, and double-well
potentials stay in ``energy_landscape_reference``.

Sign conventions
----------------
- Temperature is positive. Energies and free energies are signed joules.
- The Boltzmann factor is ``exp(−E / k_B T)``. A shift of every energy by
  the same constant multiplies every factor by the same number and does not
  change the canonical probabilities.
- Helmholtz free energy ``F = U − T S``. Gibbs free energy ``G = H − T S``.
- For a discrete spectrum, ``Z = Σ g_i exp(−E_i / k_B T)`` and
  ``F = −k_B T ln Z``. The mean energy is ``Σ p_i E_i``.
- Probabilities and the mean energy are normalized from weights shifted by
  the minimum energy. They stay defined when the absolute partition
  function underflows. Only ``discrete_partition_function`` reports an
  unrepresentable absolute ``Z``.
- A two-level system has ground energy 0 and gap ``ε > 0``.
"""

from __future__ import annotations

import math

from ssislib.kinetic_theory_reference import K_BOLTZMANN
from ssislib.vacuum_validation import _finite

__all__ = (
    "boltzmann_factor",
    "canonical_mean_energy",
    "canonical_probabilities",
    "discrete_partition_function",
    "gibbs_free_energy",
    "helmholtz_free_energy",
    "helmholtz_from_partition",
    "thermal_energy",
    "two_level_mean_energy",
    "two_level_partition_function",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _degeneracy(value: float, name: str) -> float:
    return _finite(value, name, positive=True)


def thermal_energy(temperature_k: float) -> float:
    """Return thermal energy ``k_B T`` [J]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    return _finite_result(K_BOLTZMANN * temperature, "thermal_energy")


def boltzmann_factor(energy_j: float, temperature_k: float) -> float:
    """Return the Boltzmann factor ``exp(−E / k_B T)``."""
    energy = _finite(energy_j, "energy_j")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    exponent = -energy / (K_BOLTZMANN * temperature)
    if exponent > 700.0:
        raise ValueError("boltzmann_factor overflows")
    if exponent < -745.0:
        return 0.0
    return _finite_result(math.exp(exponent), "boltzmann_factor")


def helmholtz_free_energy(
    internal_energy_j: float,
    temperature_k: float,
    entropy_j_per_k: float,
) -> float:
    """Return Helmholtz free energy ``F = U − T S`` [J]."""
    energy = _finite(internal_energy_j, "internal_energy_j")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    entropy = _finite(entropy_j_per_k, "entropy_j_per_k")
    return _finite_result(energy - temperature * entropy, "helmholtz_free_energy")


def gibbs_free_energy(
    enthalpy_j: float,
    temperature_k: float,
    entropy_j_per_k: float,
) -> float:
    """Return Gibbs free energy ``G = H − T S`` [J or J/mol]."""
    enthalpy = _finite(enthalpy_j, "enthalpy_j")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    entropy = _finite(entropy_j_per_k, "entropy_j_per_k")
    return _finite_result(enthalpy - temperature * entropy, "gibbs_free_energy")


def _spectrum(energies_j, degeneracies) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if type(energies_j) not in (list, tuple) or len(energies_j) == 0:
        raise ValueError("energies_j must be a nonempty list or tuple")
    energies = tuple(_finite(value, f"energies_j[{index}]") for index, value in enumerate(energies_j))
    if degeneracies is None:
        weights = tuple(1.0 for _ in energies)
    else:
        if type(degeneracies) not in (list, tuple) or len(degeneracies) != len(energies):
            raise ValueError("degeneracies must match energies_j")
        weights = tuple(
            _degeneracy(value, f"degeneracies[{index}]") for index, value in enumerate(degeneracies)
        )
    return energies, weights


def _shifted_weights(
    energies: tuple[float, ...],
    weights: tuple[float, ...],
    temperature_k: float,
) -> tuple[tuple[float, ...], float, float]:
    shift = min(energies)
    shifted = tuple(
        weight * boltzmann_factor(energy - shift, temperature_k)
        for energy, weight in zip(energies, weights)
    )
    total = math.fsum(shifted)
    if total == 0.0 or not math.isfinite(total):
        raise ValueError("shifted canonical weights must be a positive finite number")
    return shifted, total, shift


def discrete_partition_function(
    energies_j,
    temperature_k: float,
    degeneracies=None,
) -> float:
    """Return ``Z = Σ g_i exp(−E_i / k_B T)`` for a discrete spectrum."""
    energies, weights = _spectrum(energies_j, degeneracies)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    _shifted, total, shift = _shifted_weights(energies, weights, temperature)
    partition = boltzmann_factor(shift, temperature) * total
    if partition == 0.0 or not math.isfinite(partition):
        raise ValueError("discrete_partition_function must be a positive finite number")
    return float(partition)


def canonical_probabilities(
    energies_j,
    temperature_k: float,
    degeneracies=None,
) -> tuple[float, ...]:
    """Return canonical probabilities ``p_i = g_i exp(−E_i / k_B T) / Z``."""
    energies, weights = _spectrum(energies_j, degeneracies)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    shifted, total, _shift = _shifted_weights(energies, weights, temperature)
    return tuple(weight / total for weight in shifted)


def canonical_mean_energy(
    energies_j,
    temperature_k: float,
    degeneracies=None,
) -> float:
    """Return canonical mean energy ``Σ p_i E_i`` [J]."""
    energies, weights = _spectrum(energies_j, degeneracies)
    probabilities = canonical_probabilities(energies, temperature_k, weights)
    mean = math.fsum(probability * energy for probability, energy in zip(probabilities, energies))
    return _finite_result(mean, "canonical_mean_energy")


def helmholtz_from_partition(partition_function: float, temperature_k: float) -> float:
    """Return Helmholtz free energy ``F = −k_B T ln Z`` [J]."""
    partition = _finite(partition_function, "partition_function", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    return _finite_result(-K_BOLTZMANN * temperature * math.log(partition), "helmholtz_from_partition")


def two_level_partition_function(
    gap_j: float,
    temperature_k: float,
    ground_degeneracy: float = 1.0,
    excited_degeneracy: float = 1.0,
) -> float:
    """Return two-level ``Z = g0 + g1 exp(−ε / k_B T)`` with ground energy 0."""
    gap = _finite(gap_j, "gap_j", positive=True)
    ground = _degeneracy(ground_degeneracy, "ground_degeneracy")
    excited = _degeneracy(excited_degeneracy, "excited_degeneracy")
    return discrete_partition_function((0.0, gap), temperature_k, (ground, excited))


def two_level_mean_energy(
    gap_j: float,
    temperature_k: float,
    ground_degeneracy: float = 1.0,
    excited_degeneracy: float = 1.0,
) -> float:
    """Return two-level mean energy [J], the Schottky energy."""
    gap = _finite(gap_j, "gap_j", positive=True)
    ground = _degeneracy(ground_degeneracy, "ground_degeneracy")
    excited = _degeneracy(excited_degeneracy, "excited_degeneracy")
    return canonical_mean_energy((0.0, gap), temperature_k, (ground, excited))
