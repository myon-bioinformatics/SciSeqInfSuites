"""Closed-form small-oscillation normal-mode reference for a planar double pendulum."""

import math

from ssislib.exam_science_common import EXAM_GRAVITY_MPS2
from ssislib.math_primitives import quadratic_positive_roots
from ssislib.vacuum_validation import _finite


def double_pendulum_small_modes(
    *,
    m1_kg: float = 1.0,
    m2_kg: float = 1.0,
    l1_m: float = 1.0,
    l2_m: float = 1.0,
    g_mps2: float = EXAM_GRAVITY_MPS2,
) -> dict[str, float]:
    """Return exact small-oscillation normal-mode frequencies and periods for a double pendulum."""
    m1 = _finite(m1_kg, "m1_kg", positive=True)
    m2 = _finite(m2_kg, "m2_kg", positive=True)
    l1 = _finite(l1_m, "l1_m", positive=True)
    l2 = _finite(l2_m, "l2_m", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)

    mu = 1.0 + m1 / m2
    b_term = mu * g * (1.0 / l1 + 1.0 / l2)
    c_term = (mu * g * g) / (l1 * l2)
    omega_low_sq, omega_high_sq = quadratic_positive_roots(b_term, c_term)
    omega_low = math.sqrt(omega_low_sq)
    omega_high = math.sqrt(omega_high_sq)

    return {
        "omega_low_rad_s": omega_low,
        "omega_high_rad_s": omega_high,
        "period_low_s": (2.0 * math.pi) / omega_low,
        "period_high_s": (2.0 * math.pi) / omega_high,
    }
