"""Closed-form Joule-heated radiative filament steady-state temperature reference."""

import math

from ssislib.blackbody_reference import STEFAN_BOLTZMANN
from ssislib.vacuum_validation import _finite


def joule_radiative_steady(
    *,
    current_a: float = 2.0,
    resistance_ohm: float = 10.0,
    emissivity: float = 0.8,
    area_m2: float = 1.0e-4,
    t_ambient_k: float = 300.0,
    heat_capacity_j_per_k: float = 0.5,
) -> dict[str, float]:
    """Return steady-state temperature T* where I^2 R = eps * sigma * A * (T^4 - T_env^4)."""
    curr = _finite(current_a, "current_a")
    res = _finite(resistance_ohm, "resistance_ohm", positive=True)
    eps = _finite(emissivity, "emissivity", positive=True)
    if eps > 1.0:
        raise ValueError("emissivity must be <= 1.0")
    area = _finite(area_m2, "area_m2", positive=True)
    t_env = _finite(t_ambient_k, "t_ambient_k", positive=True)
    c_th = _finite(heat_capacity_j_per_k, "heat_capacity_j_per_k", positive=True)

    power_w = curr * curr * res
    rad_coeff = eps * STEFAN_BOLTZMANN * area
    t_star = math.sqrt(math.hypot(t_env * t_env, math.sqrt(power_w / rad_coeff)))
    tau_lin = c_th / (4.0 * rad_coeff * (t_star**3))

    return {
        "joule_power_w": power_w,
        "steady_temp_k": t_star,
        "linearized_tau_s": tau_lin,
    }
