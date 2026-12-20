"""Independent wave-relation closed-form reference (stdlib only).

SI units: metre per second (m/s), hertz (Hz), metre (m).

Pipe and string mode frequencies stay in ``acoustic_pipe_reference`` and
``vibrating_string_reference``. Sound speed from gas properties stays in
``sound_speed_reference``. This module exposes ``v = f λ``.

Sign conventions
----------------
- Speed, frequency, and wavelength are positive.
- Larger frequency at fixed speed gives a shorter wavelength.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "wave_frequency",
    "wave_speed",
    "wave_wavelength",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def wave_speed(frequency_hz: float, wavelength_m: float) -> float:
    """Return wave speed ``v = f λ`` [m/s]."""
    frequency = _finite(frequency_hz, "frequency_hz", positive=True)
    wavelength = _finite(wavelength_m, "wavelength_m", positive=True)
    return _finite_result(frequency * wavelength, "wave_speed")


def wave_wavelength(speed_mps: float, frequency_hz: float) -> float:
    """Return wavelength ``λ = v / f`` [m]."""
    speed = _finite(speed_mps, "speed_mps", positive=True)
    frequency = _finite(frequency_hz, "frequency_hz", positive=True)
    return _finite_result(speed / frequency, "wave_wavelength")


def wave_frequency(speed_mps: float, wavelength_m: float) -> float:
    """Return frequency ``f = v / λ`` [Hz]."""
    speed = _finite(speed_mps, "speed_mps", positive=True)
    wavelength = _finite(wavelength_m, "wavelength_m", positive=True)
    return _finite_result(speed / wavelength, "wave_frequency")
