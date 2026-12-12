"""Closed-form Foucault pendulum precession reference on a rotating Earth."""

import math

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
    lat = _finite(latitude_deg, "latitude_deg")
    if lat <= -90.0 or lat >= 90.0 or lat == 0.0:
        raise ValueError("latitude_deg must be in (-90, 90) and non-zero")
    omega_e = _finite(omega_earth_rad_s, "omega_earth_rad_s", positive=True)

    omega0 = math.sqrt(g / length)
    omega_z = omega_e * math.sin(math.radians(lat))
    precession_period = (2.0 * math.pi) / abs(omega_z)
    hourly_deg = math.degrees(abs(omega_z) * 3600.0)

    return {
        "omega0_rad_s": omega0,
        "precession_rate_rad_s": -omega_z,
        "precession_period_s": precession_period,
        "hourly_rotation_deg": hourly_deg,
    }
