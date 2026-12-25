"""Independent ideal-gas kinetic-theory closed-form reference (stdlib only).

SI units: kelvin (K), kilogram per mole (kg/mol), metre per second (m/s),
joule (J). The gas constant ``R`` is reused from ``exam_science_common.R_GAS``.

Boltzmann constant
------------------
Boltzmann's constant and Avogadro's number are SI defining constants.
Reuse both from ``exam_science_common``, which derives ``R = N_A k_B``.

Sign conventions
----------------
- Temperature ``T > 0`` is absolute temperature.
- Molar mass ``M > 0``.
- RMS speed ``v_rms = sqrt(3 R T / M)`` is positive.
- Mean translational kinetic energy per molecule is ``(3/2) k_B T``.
- Mean translational kinetic energy per mole is ``(3/2) R T``.
- The molar mean equals ``N_A`` times the molecular mean.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import AVOGADRO_PER_MOL, K_BOLTZMANN, R_GAS
from ssislib.vacuum_validation import _finite

__all__ = (
    "K_BOLTZMANN",
    "avogadro_number",
    "mean_molecular_translational_energy",
    "molar_mean_translational_energy",
    "rms_speed",
)


def avogadro_number() -> float:
    """Return the SI defining Avogadro constant ``N_A`` [1/mol]."""
    return AVOGADRO_PER_MOL


def rms_speed(temperature_k: float, molar_mass_kg_per_mol: float) -> float:
    """Return RMS speed ``v_rms = sqrt(3 R T / M)`` [m/s]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    molar_mass = _finite(molar_mass_kg_per_mol, "molar_mass_kg_per_mol", positive=True)
    speed = math.sqrt(3.0 * R_GAS * temperature / molar_mass)
    return _finite(speed, "rms_speed")


def mean_molecular_translational_energy(temperature_k: float) -> float:
    """Return mean translational kinetic energy per molecule ``(3/2) k_B T`` [J]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    energy = 1.5 * K_BOLTZMANN * temperature
    return _finite(energy, "mean_molecular_translational_energy")


def molar_mean_translational_energy(temperature_k: float) -> float:
    """Return mean translational kinetic energy per mole ``(3/2) R T`` [J/mol]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    energy = 1.5 * R_GAS * temperature
    return _finite(energy, "molar_mean_translational_energy")
