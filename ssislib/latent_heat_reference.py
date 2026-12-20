"""Independent latent-heat closed-form reference (stdlib only).

SI units: kilogram (kg), joule per kilogram (J/kg), joule (J).

The latent heat ``L`` is a caller input. This module ships no substance
table. During a pure melting or vaporization step at constant pressure the
temperature stays at the transition temperature; sensible heating with a
heat capacity is outside this module.

Sign conventions
----------------
- Mass ``m > 0``.
- Latent heat ``L`` is signed by the direction of the caller’s process.
  A positive ``L`` with positive mass gives positive ``Q``, heat absorbed
  by the sample (melting or vaporization as tabulated). Freezing or
  condensation is the caller’s negative ``L``, or an explicit sign choice
  documented by the caller.
- Heat ``Q = m L`` therefore carries the sign of ``L``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "latent_heat",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def latent_heat(
    mass_kg: float,
    latent_heat_j_per_kg: float,
) -> float:
    """Return transition heat ``Q = m L`` [J] at the phase-change temperature."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    latent = _finite(latent_heat_j_per_kg, "latent_heat_j_per_kg")
    return _finite_result(mass * latent, "latent_heat")
