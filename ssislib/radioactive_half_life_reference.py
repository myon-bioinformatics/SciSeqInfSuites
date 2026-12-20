"""Independent radioactive half-life closed-form reference (stdlib only).

SI units: inverse second (1/s) for the decay constant, second (s) for time
and half-life, and becquerel (Bq) for activity when the remaining quantity
is a nucleus count. The remaining quantity may also be a mass or a mole
count; the algebra is the same.

Bateman chains stay in ``ssislib/bateman_decay_reference.py`` and
``exam_science_catalog.radioactive_decay_chain``. This module is the
single-species exponential law and does not reimplement those chains.

Sign conventions
----------------
- Decay constant ``λ > 0``. Half-life ``T_half = ln(2) / λ`` is positive.
- Time ``t ≥ 0``. Remaining quantity decreases from a nonnegative ``N0``.
- Activity ``A = λ N`` is nonnegative.
- The two remaining-quantity forms
  ``N(t) = N0 exp(−λ t)`` and ``N(t) = N0 (1/2)^(t / T_half)`` are equal.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "decay_activity",
    "half_life",
    "remaining_quantity",
    "remaining_quantity_from_half_life",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def half_life(decay_constant_per_s: float) -> float:
    """Return half-life ``T_half = ln(2) / λ`` [s]."""
    decay = _finite(decay_constant_per_s, "decay_constant_per_s", positive=True)
    return _finite_result(math.log(2.0) / decay, "half_life")


def remaining_quantity(
    initial_quantity: float,
    decay_constant_per_s: float,
    time_s: float,
) -> float:
    """Return remaining quantity ``N(t) = N0 exp(−λ t)``."""
    initial = _finite(initial_quantity, "initial_quantity", nonnegative=True)
    decay = _finite(decay_constant_per_s, "decay_constant_per_s", positive=True)
    time = _finite(time_s, "time_s", nonnegative=True)
    remaining = initial * math.exp(-decay * time)
    return _finite_result(remaining, "remaining_quantity")


def remaining_quantity_from_half_life(
    initial_quantity: float,
    half_life_s: float,
    time_s: float,
) -> float:
    """Return remaining quantity ``N(t) = N0 (1/2)^(t / T_half)``."""
    initial = _finite(initial_quantity, "initial_quantity", nonnegative=True)
    half = _finite(half_life_s, "half_life_s", positive=True)
    time = _finite(time_s, "time_s", nonnegative=True)
    remaining = initial * (0.5 ** (time / half))
    return _finite_result(remaining, "remaining_quantity_from_half_life")


def decay_activity(decay_constant_per_s: float, remaining: float) -> float:
    """Return activity ``A = λ N``."""
    decay = _finite(decay_constant_per_s, "decay_constant_per_s", positive=True)
    quantity = _finite(remaining, "remaining", nonnegative=True)
    return _finite_result(decay * quantity, "decay_activity")
