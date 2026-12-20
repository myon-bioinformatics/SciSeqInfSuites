"""Independent photon energy and momentum closed-form reference (stdlib only).

SI units: hertz (Hz), metre (m), joule (J), kilogram metre per second
(kg m/s). Planck's constant and the speed of light are reused from
``exam_science_common``.

The photoelectric stopping potential stays in
``photoelectric_effect_reference``. Compton shift and Bohr transitions stay
in the exam catalog. de Broglie wavelength stays in ``de_broglie_reference``.
This module exposes the free-photon relations.

Sign conventions
----------------
- Frequency ``f > 0`` and wavelength ``λ > 0``.
- Energy ``E = h f = h c / λ`` is positive.
- Momentum magnitude ``p = h / λ = E / c`` is positive.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import C_LIGHT, H_PLANCK
from ssislib.vacuum_validation import _finite

__all__ = (
    "photon_energy_from_frequency",
    "photon_energy_from_wavelength",
    "photon_momentum_from_wavelength",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def photon_energy_from_frequency(frequency_hz: float) -> float:
    """Return photon energy ``E = h f`` [J]."""
    frequency = _finite(frequency_hz, "frequency_hz", positive=True)
    return _finite_result(H_PLANCK * frequency, "photon_energy_from_frequency")


def photon_energy_from_wavelength(wavelength_m: float) -> float:
    """Return photon energy ``E = h c / λ`` [J]."""
    wavelength = _finite(wavelength_m, "wavelength_m", positive=True)
    return _finite_result(H_PLANCK * C_LIGHT / wavelength, "photon_energy_from_wavelength")


def photon_momentum_from_wavelength(wavelength_m: float) -> float:
    """Return photon momentum magnitude ``p = h / λ`` [kg m/s]."""
    wavelength = _finite(wavelength_m, "wavelength_m", positive=True)
    return _finite_result(H_PLANCK / wavelength, "photon_momentum_from_wavelength")
