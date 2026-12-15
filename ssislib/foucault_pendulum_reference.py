"""Closed-form Foucault pendulum precession reference on a rotating Earth."""

import math

from ssislib.math_primitives import spherical_normal_rate
from ssislib.vacuum_validation import _finite


def foucault_pendulum_precession(
    *,
    length_m: float = 10.0,
    g_mps2: float = 9.8,
    latitude_deg: float = 35.0,
    omega_earth_rad_s: float = 7.292115e-5,
) -> dict[str, float]:
    """Return natural frequency, precession rate, precession period, and hourly rotation (deg)."""
    length = _finite(length_m, "length_m", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)

    omega0 = math.sqrt(g / length)
    omega_z = spherical_normal_rate(latitude_deg, omega_earth_rad_s)
    precession_period = (2.0 * math.pi) / abs(omega_z)
    hourly_deg = math.degrees(abs(omega_z) * 3600.0)

    return {
        "omega0_rad_s": omega0,
        "precession_rate_rad_s": -omega_z,
        "precession_period_s": precession_period,
        "hourly_rotation_deg": hourly_deg,
    }
