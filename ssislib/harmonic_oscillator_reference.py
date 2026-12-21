"""Independent quantum harmonic-oscillator energy closed-form reference (stdlib only).

SI units: hertz (Hz), joule (J). Planck's constant is reused from
``exam_science_common.H_PLANCK``. Classical spring energy stays in
``hooke_law_reference``. The simple-harmonic Hamiltonian stays in
``hamiltonian_mechanics_reference``.

Sign conventions
----------------
- Quantum number ``n`` is a nonnegative integer. The ground state is ``n = 0``.
- Frequency is positive.
- Level energy ``E_n = (n + 1/2) h f`` [J]. Zero-point energy is ``E_0``.
"""

from __future__ import annotations

import math
from typing import Any

from ssislib.exam_science_common import H_PLANCK
from ssislib.kinetic_theory_reference import K_BOLTZMANN
from ssislib.vacuum_validation import _finite

__all__ = (
    "harmonic_oscillator_energy",
    "harmonic_oscillator_thermal_energy",
    "harmonic_zero_point_energy",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def harmonic_oscillator_energy(quantum_n: int, frequency_hz: float) -> float:
    """Return oscillator level energy ``E_n = (n + 1/2) h f`` [J]."""
    n = _nonnegative_int(quantum_n, "quantum_n")
    frequency = _finite(frequency_hz, "frequency_hz", positive=True)
    energy = (n + 0.5) * H_PLANCK * frequency
    return _finite_result(energy, "harmonic_oscillator_energy")


def harmonic_zero_point_energy(frequency_hz: float) -> float:
    """Return zero-point energy ``(1/2) h f`` [J]."""
    return harmonic_oscillator_energy(0, frequency_hz)


def harmonic_oscillator_thermal_energy(frequency_hz: float, temperature_k: float) -> float:
    """Return thermal mean energy ``h f / 2 + h f / (exp(h f / k_B T) − 1)`` [J]."""
    zero = harmonic_zero_point_energy(frequency_hz)
    frequency = _finite(frequency_hz, "frequency_hz", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    reduced = (H_PLANCK * frequency) / (K_BOLTZMANN * temperature)
    if reduced > 700.0:
        return zero
    thermal = zero + (H_PLANCK * frequency) / math.expm1(reduced)
    return _finite_result(thermal, "harmonic_oscillator_thermal_energy")
