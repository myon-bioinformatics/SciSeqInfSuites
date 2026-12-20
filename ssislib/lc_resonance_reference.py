"""Independent ideal LC resonance closed-form reference (stdlib only).

SI units: henry (H), farad (F), radian per second (rad/s), hertz (Hz).

The damped RLC natural response stays in ``rlc_circuit_reference``. This
module exposes the resistance-free LC frequency.

Sign conventions
----------------
- Inductance and capacitance are positive.
- Angular frequency ``ω = 1 / sqrt(L C)``.
- Frequency ``f = ω / (2 π)``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "lc_angular_frequency",
    "lc_frequency",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def lc_angular_frequency(inductance_h: float, capacitance_f: float) -> float:
    """Return ideal LC angular frequency ``ω = 1 / sqrt(L C)`` [rad/s]."""
    inductance = _finite(inductance_h, "inductance_h", positive=True)
    capacitance = _finite(capacitance_f, "capacitance_f", positive=True)
    return _finite_result(1.0 / math.sqrt(inductance * capacitance), "lc_angular_frequency")


def lc_frequency(inductance_h: float, capacitance_f: float) -> float:
    """Return ideal LC frequency ``f = 1 / (2 π sqrt(L C))`` [Hz]."""
    omega = lc_angular_frequency(inductance_h, capacitance_f)
    return _finite_result(omega / (2.0 * math.pi), "lc_frequency")
