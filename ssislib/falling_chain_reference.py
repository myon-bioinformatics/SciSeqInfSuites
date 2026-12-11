"""Independent analytic reference for a uniform chain falling onto a scale (stdlib only).

Derivation of coefficients during fall (0 <= t <= T, T = sqrt(2*L/g)):
1. Free-fall distance y(t) = 0.5*g*t^2 = L*(t/T)^2, speed v(t) = g*t.
2. Landed static weight: F_static = lambda*y(t)*g = 1 * M*g*(t/T)^2  (coeff = 1).
3. Momentum flux stopping at speed v(t):
   F_impulse = dp/dt = v(t)*(dm/dt) = lambda*v(t)^2 = lambda*(2*g*y(t))
             = 2 * M*g*(t/T)^2                                       (coeff = 2).
4. Total scale force: F(t) = (1 + 2) * M*g*(t/T)^2 = 3 * M*g*(t/T)^2 (coeff = 3).
5. Time-averaged force over [0, T]: (1/T) * integral_0^T 3*M*g*(t/T)^2 dt = M*g.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite


def falling_chain_scale(
    time_s: float,
    *,
    mass_kg: float = 1.0,
    length_m: float = 1.0,
    gravity: float = 9.80665,
) -> dict[str, float | bool]:
    """Return closed-form static, impulse, and total scale mass & coefficients at ``time_s``."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    g = _finite(gravity, "gravity", positive=True)

    t_end = math.sqrt((2.0 * length) / g)
    if t <= t_end:
        y = 0.5 * g * t * t
        frac = min(1.0, y / length)
        static_coeff = 1.0
        impulse_coeff = 2.0
        static_mass = static_coeff * m * frac
        impulse_mass = impulse_coeff * m * frac
        scale_mass = static_mass + impulse_mass
        falling = True
    else:
        y = length
        frac = 1.0
        static_coeff = 1.0
        impulse_coeff = 0.0
        static_mass = m
        impulse_mass = 0.0
        scale_mass = m
        falling = False

    return {
        "time_s": t,
        "fall_duration_s": t_end,
        "falling": falling,
        "fallen_fraction": frac,
        "fallen_length_m": y,
        "static_coeff": static_coeff,
        "impulse_coeff": impulse_coeff,
        "total_coeff": static_coeff + impulse_coeff,
        "static_mass_kg": static_mass,
        "impulse_mass_kg": impulse_mass,
        "scale_mass_kg": scale_mass,
        "max_scale_mass_kg": 3.0 * m,
    }


def falling_chain_series(
    *,
    mass_kg: float = 1.0,
    length_m: float = 1.0,
    gravity: float = 9.80665,
    steps: int = 10,
) -> list[dict[str, float | bool]]:
    """Sample intermediate times across ``[0, T]`` (``steps + 1`` points)."""
    m = _finite(mass_kg, "mass_kg", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    g = _finite(gravity, "gravity", positive=True)
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    t_end = math.sqrt((2.0 * length) / g)
    return [
        falling_chain_scale((k / steps) * t_end, mass_kg=m, length_m=length, gravity=g)
        for k in range(steps + 1)
    ]
