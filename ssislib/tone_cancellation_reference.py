"""Pure-tone superposition and ideal cancellation closed forms (stdlib only).

A pure tone is the pressure ``p(t) = A sin(2 π f t + φ)``. Two tones of
the same frequency add. A half-period shift reverses the sign, so equal
amplitudes cancel. Ideal active cancellation plays the inverted tone at
the ear; the residual is the sum. Real cancellation is incomplete, and
this module states only the ideal residual.

Sound speed stays in ``sound_speed_from_molar_mass``. Wavelength stays
in ``wave_wavelength``. This module does not recompute either formula.
The harmonic-addition identity stays in Aoi. Discrete wheel and tone
samples stay in FluidFullSpeedSimulation.

The defaults are a model, not a measurement from the short: 440 Hz,
amplitude 1 Pa, dry air at 293.15 K.

Sign conventions
----------------
- Frequency and sound-speed inputs are positive; amplitude magnitude is nonnegative.
- Phase is in radians. A shift of ``π`` is a half period.
- Pressure is positive in the sine convention above.
"""

from __future__ import annotations

import math

from ssislib.sound_speed_reference import sound_speed_from_molar_mass
from ssislib.vacuum_validation import _finite
from ssislib.wave_relation_reference import wave_wavelength

__all__ = (
    "DEFAULT_AMPLITUDE_PA",
    "DEFAULT_FREQUENCY_HZ",
    "ideal_cancellation_reference",
    "pure_tone_pressure",
    "tone_pair_reference",
)

DEFAULT_FREQUENCY_HZ = 440.0
DEFAULT_AMPLITUDE_PA = 1.0
DEFAULT_GAMMA = 1.4
DEFAULT_TEMPERATURE_K = 293.15
DEFAULT_MOLAR_MASS_KG_PER_MOL = 0.02897


def pure_tone_pressure(
    time_s: float,
    *,
    amplitude_pa: float = DEFAULT_AMPLITUDE_PA,
    frequency_hz: float = DEFAULT_FREQUENCY_HZ,
    phase_rad: float = 0.0,
) -> float:
    """Return ``A sin(2 π f t + φ)`` [Pa]."""
    time = _finite(time_s, "time_s")
    amplitude = _finite(amplitude_pa, "amplitude_pa", nonnegative=True)
    frequency = _finite(frequency_hz, "frequency_hz", positive=True)
    phase = _finite(phase_rad, "phase_rad")
    pressure = amplitude * math.sin(2.0 * math.pi * frequency * time + phase)
    return _finite(pressure, "pure_tone_pressure")


def tone_pair_reference(
    time_s: float = 0.0,
    *,
    amplitude_pa: float = DEFAULT_AMPLITUDE_PA,
    frequency_hz: float = DEFAULT_FREQUENCY_HZ,
    phase_shift_rad: float = math.pi,
) -> dict[str, float]:
    """Return two equal pure tones and their sum at one time."""
    shift = _finite(phase_shift_rad, "phase_shift_rad")
    first = pure_tone_pressure(
        time_s,
        amplitude_pa=amplitude_pa,
        frequency_hz=frequency_hz,
    )
    # An exact half-period shift is the inverse, even when adding π to a
    # large floating-point phase would round away the shift.
    if abs(math.remainder(shift, math.tau)) == math.pi:
        second = -first
    else:
        second = pure_tone_pressure(
            time_s,
            amplitude_pa=amplitude_pa,
            frequency_hz=frequency_hz,
            phase_rad=shift,
        )
    speed = sound_speed_from_molar_mass(
        DEFAULT_GAMMA,
        DEFAULT_TEMPERATURE_K,
        DEFAULT_MOLAR_MASS_KG_PER_MOL,
    )
    wavelength = wave_wavelength(speed, frequency_hz)
    return {
        "first_pa": first,
        "second_pa": second,
        "sum_pa": _finite(first + second, "sum_pa"),
        "sound_speed_mps": speed,
        "wavelength_m": wavelength,
        "period_s": 1.0 / _finite(frequency_hz, "frequency_hz", positive=True),
    }


def ideal_cancellation_reference(
    time_s: float = 0.0,
    *,
    amplitude_pa: float = DEFAULT_AMPLITUDE_PA,
    frequency_hz: float = DEFAULT_FREQUENCY_HZ,
) -> dict[str, float]:
    """Return the ideal residual of a tone plus its inverse."""
    pair = tone_pair_reference(
        time_s,
        amplitude_pa=amplitude_pa,
        frequency_hz=frequency_hz,
        phase_shift_rad=math.pi,
    )
    return {
        "external_pa": pair["first_pa"],
        "inverse_pa": pair["second_pa"],
        "residual_pa": pair["sum_pa"],
        "wavelength_m": pair["wavelength_m"],
        "sound_speed_mps": pair["sound_speed_mps"],
    }
