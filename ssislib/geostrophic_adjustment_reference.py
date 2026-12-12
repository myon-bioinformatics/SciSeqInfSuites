"""Closed-form geostrophic adjustment and Rossby deformation radius reference."""

import math

from ssislib.vacuum_validation import _finite

EARTH_OMEGA_RAD_S = 7.2921159e-5


def geostrophic_equilibrium_state(
    *,
    latitude_deg: float = 35.0,
    depth_m: float = 1000.0,
    gravity_mps2: float = 9.80665,
    geostrophic_u_mps: float = 10.0,
    omega_rad_s: float = EARTH_OMEGA_RAD_S,
) -> dict[str, float]:
    """Return Coriolis f, Rossby deformation radius Rd, and inertial period."""
    lat = _finite(latitude_deg, "latitude_deg")
    if abs(lat) > 90.0 or lat == 0.0:
        raise ValueError("latitude_deg must be non-zero in [-90, 90]")
    h = _finite(depth_m, "depth_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    ug = _finite(geostrophic_u_mps, "geostrophic_u_mps")
    omega = _finite(omega_rad_s, "omega_rad_s", positive=True)

    f = 2.0 * omega * math.sin(math.radians(lat))
    c_wave = math.sqrt(g * h)
    rossby_radius = c_wave / abs(f)
    inertial_period_s = (2.0 * math.pi) / abs(f)

    return {
        "coriolis_f_rad_s": f,
        "wave_speed_mps": c_wave,
        "rossby_radius_m": rossby_radius,
        "inertial_period_s": inertial_period_s,
        "geostrophic_u_mps": ug,
    }
