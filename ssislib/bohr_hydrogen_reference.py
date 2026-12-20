"""Independent Bohr hydrogen closed-form reference (stdlib only).

SI units: joule (J), electronvolt (eV), metre (m). The Rydberg energy,
elementary charge, Planck constant, and speed of light are reused from
``exam_science_common``.

Photon energy from frequency or wavelength stays in ``photon_reference``.
The exam solver ``bohr_hydrogen_transition`` calls this module.

Sign conventions
----------------
- Principal quantum numbers are positive integers and must differ for a
  transition.
- Level energy is ``E_n = −Ry / n²`` in electronvolts, with the ionization
  limit at zero.
- Transition energy is the absolute difference of the two levels.
- Photon wavelength is ``h c / |ΔE|``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import C_LIGHT, E_CHARGE, H_PLANCK, RYDBERG_EV
from ssislib.vacuum_validation import _finite

__all__ = (
    "bohr_level_energy_ev",
    "bohr_transition",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _level(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def bohr_level_energy_ev(principal_n: int) -> float:
    """Return Bohr level energy ``−Ry / n²`` [eV]."""
    level = _level(principal_n, "principal_n")
    return _finite_result(-RYDBERG_EV / (level * level), "bohr_level_energy_ev")


def bohr_transition(n_initial: int, n_final: int) -> dict[str, float]:
    """Return transition energy [eV], energy [J], and photon wavelength [m]."""
    initial = _level(n_initial, "n_initial")
    final = _level(n_final, "n_final")
    if initial == final:
        raise ValueError("n_initial and n_final must differ")
    delta_e_ev = abs(bohr_level_energy_ev(final) - bohr_level_energy_ev(initial))
    delta_e_j = delta_e_ev * E_CHARGE
    wavelength = (H_PLANCK * C_LIGHT) / delta_e_j
    return {
        "photon_energy_ev": _finite_result(delta_e_ev, "photon_energy_ev"),
        "photon_energy_j": _finite_result(delta_e_j, "photon_energy_j"),
        "wavelength_m": _finite_result(wavelength, "wavelength_m"),
    }
