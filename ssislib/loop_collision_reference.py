"""Independent analytic reference for colliding-coaster vertical loop (stdlib only).

Computes closed-form post-collision speed, minimum release height for looping
(both completely inelastic e=0 and elastic e=1, or general restitution e in
[0, 1]), dimensionless normal force at the top, and detachment angle when the
coaster leaves the circular track before reaching the top.

The functions do not run, fit, or validate a particular simulation engine.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.math_primitives import clamp_unit, normalized_pair
from ssislib.vacuum_validation import _finite


def _speed_ratio(m_a: float, m_b: float, e: float) -> float:
    if m_b == 0.0:
        return 1.0  # A single coaster has no collision.
    fraction, _, _ = normalized_pair(m_a, m_b)
    return (1.0 + e) * fraction


def min_release_height(
    radius_m: float,
    *,
    mass_a_kg: float = 1.0,
    mass_b_kg: float = 1.0,
    restitution: float = 1.0,
) -> float:
    """Return the minimum release height h_min to clear a vertical loop of radius R.

    For a single coaster without collision, pass ``mass_b_kg=0.0`` (gives 2.5 * R).
    For two equal masses, elastic collision (e=1) needs 2.5 * R whereas
    completely inelastic collision (e=0) needs 10 * R (4x higher).
    """
    r = _finite(radius_m, "radius_m", positive=True)
    m_a = _finite(mass_a_kg, "mass_a_kg", positive=True)
    m_b = _finite(mass_b_kg, "mass_b_kg", nonnegative=True)
    e = _finite(restitution, "restitution", nonnegative=True)
    if e > 1.0:
        raise ValueError("restitution must lie in [0, 1]")
    speed_ratio = _speed_ratio(m_a, m_b, e)
    if speed_ratio == 0.0:
        return math.inf
    ratio = 1.0 / speed_ratio
    return 2.5 * r * ratio * ratio


def loop_state(
    release_height_m: float,
    radius_m: float,
    *,
    mass_a_kg: float = 1.0,
    mass_b_kg: float = 1.0,
    restitution: float = 1.0,
    gravity: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float | bool | None]:
    """Return closed-form post-collision speed and vertical-loop outcomes."""
    h = _finite(release_height_m, "release_height_m", nonnegative=True)
    r = _finite(radius_m, "radius_m", positive=True)
    m_a = _finite(mass_a_kg, "mass_a_kg", positive=True)
    m_b = _finite(mass_b_kg, "mass_b_kg", nonnegative=True)
    e = _finite(restitution, "restitution", nonnegative=True)
    if e > 1.0:
        raise ValueError("restitution must lie in [0, 1]")
    g = _finite(gravity, "gravity", positive=True)

    v_pre = math.sqrt(2.0 * g * h)
    v_launch = _speed_ratio(m_a, m_b, e) * v_pre
    v_sq_over_gr = (v_launch * v_launch) / (g * r)
    clears = v_sq_over_gr >= 5.0

    detach_angle_deg: float | None = None
    if 2.0 < v_sq_over_gr < 5.0:
        cos_theta = clamp_unit((2.0 - v_sq_over_gr) / 3.0)
        detach_angle_deg = math.degrees(math.acos(cos_theta))

    return {
        "v_pre_mps": v_pre,
        "v_launch_mps": v_launch,
        "top_normal_over_mg": v_sq_over_gr - 5.0,
        "clears_loop": clears,
        "detach_angle_deg": detach_angle_deg,
    }
