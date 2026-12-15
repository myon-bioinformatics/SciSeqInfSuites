"""Closed-form analytic reference for horizontal Coriolis inertial oscillations."""

import math

from ssislib.math_primitives import integrate_clockwise_rotation_2d
from ssislib.vacuum_validation import _finite


def coriolis_inertial_circle(
    time_s: float,
    *,
    omega_earth_rad_s: float = 7.292115e-5,
    latitude_deg: float = 35.0,
    vx0_mps: float = 10.0,
    vy0_mps: float = 0.0,
) -> dict[str, float]:
    """Return Coriolis parameter f, inertial period, radius, and exact (x, y, vx, vy)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    omega = _finite(omega_earth_rad_s, "omega_earth_rad_s", positive=True)
    lat = _finite(latitude_deg, "latitude_deg")
    if lat <= -90.0 or lat >= 90.0 or lat == 0.0:
        raise ValueError("latitude_deg must be in (-90, 90) and non-zero")
    vx0 = _finite(vx0_mps, "vx0_mps")
    vy0 = _finite(vy0_mps, "vy0_mps")

    f = 2.0 * omega * math.sin(math.radians(lat))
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
