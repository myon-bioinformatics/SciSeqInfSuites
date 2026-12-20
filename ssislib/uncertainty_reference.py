"""Independent Heisenberg uncertainty closed-form reference (stdlib only).

SI units: metre (m), kilogram metre per second (kg m/s), joule second (J s).
Planck's constant is reused from ``exam_science_common.H_PLANCK``.

This module exposes the minimum product ``Δx Δp ≥ ħ / 2``. It is not a
wave-packet solver.

Sign conventions
----------------
- ``ħ = h / (2 π)``.
- Position uncertainty ``Δx > 0``.
- The minimum momentum uncertainty is ``ħ / (2 Δx)``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import H_PLANCK
from ssislib.vacuum_validation import _finite

__all__ = (
    "minimum_momentum_uncertainty",
    "reduced_planck_constant",
    "uncertainty_product_bound",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def reduced_planck_constant() -> float:
    """Return ``ħ = h / (2 π)`` [J s]."""
    return H_PLANCK / (2.0 * math.pi)


def uncertainty_product_bound() -> float:
    """Return the minimum product ``ħ / 2`` [J s]."""
    return reduced_planck_constant() / 2.0


def minimum_momentum_uncertainty(position_uncertainty_m: float) -> float:
    """Return the minimum ``Δp = ħ / (2 Δx)`` [kg m/s]."""
    delta_x = _finite(position_uncertainty_m, "position_uncertainty_m", positive=True)
    return _finite_result(
        uncertainty_product_bound() / delta_x,
        "minimum_momentum_uncertainty",
    )
