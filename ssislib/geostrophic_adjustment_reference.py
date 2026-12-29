"""Closed-form geostrophic adjustment and Rossby deformation radius reference."""

import math

from ssislib.exam_science_common import EARTH_OMEGA_RAD_S, STANDARD_GRAVITY_MPS2
from ssislib.math_primitives import spherical_normal_rate
from ssislib.vacuum_validation import _finite


def geostrophic_equilibrium_state(
    *,
    latitude_deg: float = 35.0,
    depth_m: float = 1000.0,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
    geostrophic_u_mps: float = 10.0,
    omega_rad_s: float = EARTH_OMEGA_RAD_S,
) -> dict[str, float]:
    """Return Coriolis f, Rossby deformation radius Rd, and inertial period."""
    h = _finite(depth_m, "depth_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    ug = _finite(geostrophic_u_mps, "geostrophic_u_mps")

    f = 2.0 * spherical_normal_rate(latitude_deg, omega_rad_s, include_poles=True)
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
