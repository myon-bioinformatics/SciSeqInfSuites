"""Stacked equal-mass blocks on a vertical spring (2009 UTokyo Physics Q1)."""

from __future__ import annotations

import math

from ssislib.calculus import solve_ode_rk4
from ssislib.exam_science_common import EXAM_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def stacked_spring_cycle(
    *,
    mass_kg: float = 1.0,
    k_n_m: float = 40.0,
    g_m_s2: float = EXAM_GRAVITY_MPS2,
    steps_per_period: int = 200,
) -> dict:
    """Model separation at natural length and elastic re-collision after one SHM period.

    Coordinates ``x`` are measured upward from the spring's natural length (``x = 0``).
    For two equal masses ``m``, the normal force ``N = -0.5 * k * x`` vanishes at ``x = 0``.
    Requiring the upper mass to return to ``x = 0`` after one single-mass period ``T``
    gives separation speed ``v_sep = 0.5 * g * T`` and initial compression ``d``.
    """
    m = _finite(mass_kg, "mass_kg", positive=True)
    k = _finite(k_n_m, "k_n_m", positive=True)
    g = _finite(g_m_s2, "g_m_s2", positive=True)
    if type(steps_per_period) is not int or steps_per_period < 20:
        raise ValueError("steps_per_period must be an integer >= 20")

    period_s = 2.0 * math.pi * math.sqrt(m / k)
    v_sep = 0.5 * g * period_s
    initial_compression_m = (m * g / k) * (2.0 + math.sqrt(4.0 + 2.0 * math.pi * math.pi))

    def rhs(_t: float, state: list[float]) -> list[float]:
        _xu, vu, xl, vl = state
        return [vu, -g, vl, -(k / m) * xl - g]

    # Period 1: separation at x = 0 with upward speed v_sep for both blocks.
    p1 = solve_ode_rk4(rhs, 0.0, [0.0, v_sep, 0.0, v_sep], period_s, steps=steps_per_period)
    xu1, vu1, xl1, vl1 = p1["y"][-1]

    # Elastic collision of equal masses at t = T swaps velocities.
    p2 = solve_ode_rk4(
        rhs, period_s, [xu1, vl1, xl1, vu1], 2.0 * period_s, steps=steps_per_period
    )

    return {
        "mass_kg": m,
        "k_n_m": k,
        "g_m_s2": g,
        "separation_x_m": 0.0,
        "period_s": period_s,
        "v_sep_m_s": v_sep,
        "initial_compression_m": initial_compression_m,
        "collision_x_upper_m": xu1,
        "collision_x_lower_m": xl1,
        "collision_v_upper_before_m_s": vu1,
        "collision_v_lower_before_m_s": vl1,
        "t": p1["t"] + p2["t"][1:],
        "y": p1["y"] + p2["y"][1:],
    }
