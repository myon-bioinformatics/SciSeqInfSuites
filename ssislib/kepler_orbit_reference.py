"""Closed-form orbital elements reference for 2D Keplerian central-force motion."""

import math

from ssislib.vacuum_validation import _finite


def kepler_orbit_elements(
    *,
    mu_m3_s2: float = 1.0,
    r0_m: float = 1.0,
    v_perp0_mps: float = 1.2,
) -> dict[str, float]:
    """Return specific energy, angular momentum, eccentricity, and bound-orbit elements."""
    mu = _finite(mu_m3_s2, "mu_m3_s2", positive=True)
    r0 = _finite(r0_m, "r0_m", positive=True)
    v0 = _finite(v_perp0_mps, "v_perp0_mps")

    specific_energy = 0.5 * v0 * v0 - mu / r0
    specific_angular_momentum = r0 * v0
    if specific_energy >= 0.0:
        raise ValueError("orbit is unbound (specific_energy >= 0); bound elliptical orbit required")

    u = (r0 * v0 * v0) / mu
    eccentricity = abs(u - 1.0)
    semi_major_axis = r0 / (2.0 - u)
    period = 2.0 * math.pi * math.sqrt((semi_major_axis**3) / mu)
    r_other = (r0 * u) / (2.0 - u)
    r_periapsis, r_apoapsis = (r0, r_other) if u >= 1.0 else (r_other, r0)

    return {
        "specific_energy_j_per_kg": specific_energy,
        "specific_angular_momentum_m2_s": specific_angular_momentum,
        "eccentricity": eccentricity,
        "semi_major_axis_m": semi_major_axis,
        "period_s": period,
        "r_periapsis_m": r_periapsis,
        "r_apoapsis_m": r_apoapsis,
    }
