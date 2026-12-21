"""Independent one-dimensional infinite-well energy closed-form reference (stdlib only).

SI units: metre (m), kilogram (kg), joule (J). Planck's constant is reused
from ``exam_science_common.H_PLANCK``.

Position moments of the well stay in the exam solver ``infinite_well_quantum``.
This module owns the energy eigenvalue.

Sign conventions
----------------
- Quantum number ``n`` is a positive integer. The ground state is ``n = 1``.
- Well length and particle mass are positive.
- Energy ``E_n = n² h² / (8 m L²)`` is positive.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import H_PLANCK, _positive_int
from ssislib.vacuum_validation import _finite

__all__ = ("infinite_well_energy",)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def infinite_well_energy(
    quantum_n: int,
    well_length_m: float,
    mass_kg: float,
) -> float:
    """Return infinite-well energy ``E_n = n² h² / (8 m L²)`` [J]."""
    n = _positive_int(quantum_n, "quantum_n")
    length = _finite(well_length_m, "well_length_m", positive=True)
    mass = _finite(mass_kg, "mass_kg", positive=True)
    energy = (n * n * H_PLANCK * H_PLANCK) / (8.0 * mass * length * length)
    return _finite_result(energy, "infinite_well_energy")
