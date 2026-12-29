"""Closed-form geometric-series reference for inelastic bouncing ball under gravity."""

import math

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def bouncing_ball_totals(
    *,
    height_m: float = 5.0,
    restitution: float = 0.8,
    g_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Return total stopping time, total path length, and initial impact speed."""
    h = _finite(height_m, "height_m", positive=True)
    e = _finite(restitution, "restitution", nonnegative=True)
    if e >= 1.0:
        raise ValueError("restitution must be < 1 for finite stopping time")
    g = _finite(g_mps2, "g_mps2", positive=True)

    t_first = math.sqrt((2.0 * h) / g)
    total_time = t_first * ((1.0 + e) / (1.0 - e))
    total_distance = h * ((1.0 + e * e) / (1.0 - e * e))
    v_impact_1 = math.sqrt(2.0 * g * h)

    return {
        "first_fall_time_s": t_first,
        "first_impact_speed_mps": v_impact_1,
        "total_stopping_time_s": total_time,
        "total_distance_m": total_distance,
    }
