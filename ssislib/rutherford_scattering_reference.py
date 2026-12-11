"""Closed-form analytic reference for Rutherford scattering in a repulsive Coulomb field."""

import math

from ssislib.vacuum_validation import _finite


def rutherford_scattering_angle(
    *,
    k_c: float = 1.0,
    mass_kg: float = 1.0,
    v_inf_mps: float = 2.0,
    impact_param_m: float = 0.5,
) -> dict[str, float]:
    """Return exact scattering angle, eccentricity, and distance of closest approach."""
    k = _finite(k_c, "k_c", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    v_inf = _finite(v_inf_mps, "v_inf_mps", positive=True)
    b = _finite(impact_param_m, "impact_param_m", positive=True)

    d_half = k / (m * v_inf * v_inf)
    theta = 2.0 * math.atan2(d_half, b)
    eccentricity = math.hypot(1.0, b / d_half)
    r_min = d_half + math.hypot(d_half, b)

    return {
        "scattering_angle_rad": theta,
        "eccentricity": eccentricity,
        "r_closest_m": r_min,
        "angular_momentum_z_kg_m2_s": -m * v_inf * b,
        "energy_j": 0.5 * m * v_inf * v_inf,
    }
