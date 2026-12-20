"""Independent Newton's-law-of-cooling closed-form reference (stdlib only).

SI units: kelvin (K), reciprocal second (s⁻¹), second (s), kelvin per second
(K/s).

Radiative ``T⁴`` cooling stays in ``radiative_cooling_reference`` and the
exam catalog. This module exposes the linear ambient law.

Sign conventions
----------------
- Cooling constant ``k > 0``.
- Rate ``dT/dt = −k (T − T_env)``. A body hotter than the environment cools.
- The closed form is ``T(t) = T_env + (T_0 − T_env) exp(−k t)``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "newton_cooling_rate",
    "newton_cooling_temperature",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def newton_cooling_rate(
    temperature_k: float,
    environment_k: float,
    cooling_constant_per_s: float,
) -> float:
    """Return ``dT/dt = −k (T − T_env)`` [K/s]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    environment = _finite(environment_k, "environment_k", positive=True)
    cooling = _finite(cooling_constant_per_s, "cooling_constant_per_s", positive=True)
    return _finite_result(-cooling * (temperature - environment), "newton_cooling_rate")


def newton_cooling_temperature(
    initial_k: float,
    environment_k: float,
    cooling_constant_per_s: float,
    time_s: float,
) -> float:
    """Return ``T(t) = T_env + (T_0 − T_env) exp(−k t)`` [K]."""
    initial = _finite(initial_k, "initial_k", positive=True)
    environment = _finite(environment_k, "environment_k", positive=True)
    cooling = _finite(cooling_constant_per_s, "cooling_constant_per_s", positive=True)
    time = _finite(time_s, "time_s", nonnegative=True)
    temperature = environment + (initial - environment) * math.exp(-cooling * time)
    return _finite_result(temperature, "newton_cooling_temperature")
