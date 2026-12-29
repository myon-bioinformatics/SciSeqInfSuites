"""Closed-form analytic reference for horizontal Coriolis inertial oscillations."""

import math

from ssislib.exam_science_common import EARTH_OMEGA_RAD_S
from ssislib.math_primitives import integrate_clockwise_rotation_2d, spherical_normal_rate
from ssislib.vacuum_validation import _finite


def coriolis_inertial_circle(
    time_s: float,
    *,
    omega_earth_rad_s: float = EARTH_OMEGA_RAD_S,
    latitude_deg: float = 35.0,
    vx0_mps: float = 10.0,
    vy0_mps: float = 0.0,
) -> dict[str, float]:
    """Return Coriolis parameter f, inertial period, radius, and exact (x, y, vx, vy)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    vx0 = _finite(vx0_mps, "vx0_mps")
    vy0 = _finite(vy0_mps, "vy0_mps")

    f = 2.0 * spherical_normal_rate(latitude_deg, omega_earth_rad_s)
    speed = math.hypot(vx0, vy0)
    period = (2.0 * math.pi) / abs(f)
    radius = speed / abs(f)

    x, y, vx, vy = integrate_clockwise_rotation_2d(vx0, vy0, f, t)

    return {
        "time_s": t,
        "coriolis_f_rad_s": f,
        "inertial_period_s": period,
        "inertial_radius_m": radius,
        "x_m": x,
        "y_m": y,
        "vx_mps": vx,
        "vy_mps": vy,
        "speed_mps": math.hypot(vx, vy),
    }
