"""Independent analytic reference for colliding-coaster vertical loop (stdlib only).

Computes closed-form post-collision speed, minimum release height for looping
(both completely inelastic e=0 and elastic e=1, or general restitution e in
[0, 1]), dimensionless normal force at the top, and detachment angle when the
coaster leaves the circular track before reaching the top.

The functions do not run, fit, or validate a particular simulation engine.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite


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
    ratio = (m_a + m_b) / ((1.0 + e) * m_a)
    return 2.5 * r * ratio * ratio


def loop_state(
    release_height_m: float,
    radius_m: float,
    *,
    mass_a_kg: float = 1.0,
    mass_b_kg: float = 1.0,
    restitution: float = 1.0,
    gravity: float = 9.80665,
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
    v_launch = ((1.0 + e) * m_a / (m_a + m_b)) * v_pre
    v_sq_over_gr = (v_launch * v_launch) / (g * r)
    clears = v_sq_over_gr >= 5.0

    detach_angle_deg: float | None = None
    if 2.0 < v_sq_over_gr < 5.0:
        cos_theta = max(-1.0, min(1.0, (2.0 - v_sq_over_gr) / 3.0))
        detach_angle_deg = math.degrees(math.acos(cos_theta))

    return {
        "v_pre_mps": v_pre,
        "v_launch_mps": v_launch,
        "top_normal_over_mg": v_sq_over_gr - 5.0,
        "clears_loop": clears,
        "detach_angle_deg": detach_angle_deg,
    }


def loop_angle_state(
    theta_deg: float,
    release_height_m: float,
    radius_m: float,
    *,
    mass_a_kg: float = 1.0,
    mass_b_kg: float = 1.0,
    restitution: float = 1.0,
    gravity: float = 9.80665,
) -> dict[str, float | bool]:
    """Return speed, height, and dimensionless normal force at intermediate angle ``theta_deg`` in [0, 180]."""
    angle = _finite(theta_deg, "theta_deg", nonnegative=True)
    if angle > 180.0:
        raise ValueError("theta_deg must lie in [0, 180]")
    base = loop_state(
        release_height_m,
        radius_m,
        mass_a_kg=mass_a_kg,
        mass_b_kg=mass_b_kg,
        restitution=restitution,
        gravity=gravity,
    )
    r = float(radius_m)
    g = float(gravity)
    v_launch = float(base["v_launch_mps"])
    rad = math.radians(angle)
    cos_t = math.cos(rad)
    height_m = r * (1.0 - cos_t)
    v_sq = v_launch * v_launch - 2.0 * g * height_m
    if v_sq <= 0.0:
        return {
            "theta_deg": angle,
            "height_m": height_m,
            "speed_mps": 0.0,
            "normal_over_mg": cos_t,
            "in_contact": False,
        }
    normal_over_mg = v_sq / (g * r) + cos_t
    return {
        "theta_deg": angle,
        "height_m": height_m,
        "speed_mps": math.sqrt(v_sq),
        "normal_over_mg": normal_over_mg,
        "in_contact": normal_over_mg >= 0.0,
    }
