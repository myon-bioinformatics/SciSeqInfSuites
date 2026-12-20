"""Independent de Broglie wavelength closed-form reference (stdlib only).

SI units: kilogram metre per second (kg m/s), kilogram (kg), joule (J),
metre (m). Planck's constant ``h`` is reused from
``exam_science_common.H_PLANCK``.

Davisson–Germer diffraction, including its internal de Broglie wavelength
for an electron accelerated through a voltage, stays in
``exam_science_wave_wien_cantilever.davisson_germer_diffraction``. This
module exposes the free-particle wavelength and does not redo that
diffraction model.

Sign conventions
----------------
- Momentum ``p > 0`` is a magnitude, so ``λ = h / p`` is positive.
- Mass ``m > 0`` and kinetic energy ``K > 0``. The nonrelativistic form is
  ``λ = h / sqrt(2 m K)``.
- Larger momentum or kinetic energy gives a shorter wavelength.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import H_PLANCK
from ssislib.vacuum_validation import _finite

__all__ = (
    "de_broglie_wavelength",
    "de_broglie_wavelength_from_kinetic_energy",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def de_broglie_wavelength(momentum_kg_mps: float) -> float:
    """Return de Broglie wavelength ``λ = h / p`` [m]."""
    momentum = _finite(momentum_kg_mps, "momentum_kg_mps", positive=True)
    wavelength = H_PLANCK / momentum
    return _finite_result(wavelength, "de_broglie_wavelength")


def de_broglie_wavelength_from_kinetic_energy(
    mass_kg: float,
    kinetic_energy_j: float,
) -> float:
    """Return nonrelativistic wavelength ``λ = h / sqrt(2 m K)`` [m] for ``K > 0``."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    kinetic = _finite(kinetic_energy_j, "kinetic_energy_j", positive=True)
    momentum = math.sqrt(2.0 * mass * kinetic)
    return de_broglie_wavelength(momentum)
