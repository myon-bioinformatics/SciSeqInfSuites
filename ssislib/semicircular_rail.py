"""Analytic projection ranges for a ball exiting bottom vs. top of a semicircular rail."""

from __future__ import annotations

import math

from ssislib.exam_science_common import EXAM_GRAVITY_MPS2


def _real(value: float, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


def semicircular_rail_ranges(
    *,
    v0_m_s: float = 10.0,
    radius_m: float = 1.0,
    g_m_s2: float = EXAM_GRAVITY_MPS2,
) -> dict:
    """Compare horizontal range from bottom (height R) vs. top (height 3R) of a semicircular rail.

    Both trajectories start at the bottom of the semicircular rail with speed ``v0_m_s``.
    Reaching the top without losing contact requires ``v0_m_s**2 >= 5 * g_m_s2 * radius_m``.
    As ``v0_m_s`` grows, ``range_top / range_bottom`` approaches ``sqrt(3)``.
    """
    v0 = _real(v0_m_s, "v0_m_s")
    r = _real(radius_m, "radius_m")
    g = _real(g_m_s2, "g_m_s2")
    if v0 < 0 or r <= 0 or g <= 0:
        raise ValueError("v0_m_s >= 0, radius_m > 0, and g_m_s2 > 0 are required")

    t_bottom = math.sqrt(2.0 * r / g)
    t_top = math.sqrt(6.0 * r / g)
    range_bottom = v0 * t_bottom
    asymptotic_ratio = math.sqrt(3.0)

    v_top_sq = v0 * v0 - 4.0 * g * r
    reaches_top = v0 * v0 >= 5.0 * g * r
    if not reaches_top:
        return {
            "v0_m_s": v0,
            "radius_m": r,
            "g_m_s2": g,
            "reaches_top": False,
            "t_bottom_s": t_bottom,
            "t_top_s": t_top,
            "v_top_m_s": None,
            "range_bottom_m": range_bottom,
            "range_top_m": None,
            "range_ratio": None,
            "asymptotic_ratio": asymptotic_ratio,
            "energy_conserved": True,
        }

    v_top = math.sqrt(v_top_sq)
    range_top = v_top * t_top
    lhs = 0.5 * v_top * v_top + 2.0 * g * r
    rhs = 0.5 * v0 * v0
    if not math.isclose(lhs, rhs, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("mechanical energy conservation violated")

    return {
        "v0_m_s": v0,
        "radius_m": r,
        "g_m_s2": g,
        "reaches_top": True,
        "t_bottom_s": t_bottom,
        "t_top_s": t_top,
        "v_top_m_s": v_top,
        "range_bottom_m": range_bottom,
        "range_top_m": range_top,
        "range_ratio": range_top / range_bottom,
        "asymptotic_ratio": asymptotic_ratio,
        "energy_conserved": True,
    }
