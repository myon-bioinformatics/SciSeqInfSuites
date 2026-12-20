"""Closed-form linearized Stefan-Boltzmann radiative cooling reference."""

from ssislib.blackbody_reference import STEFAN_BOLTZMANN
from ssislib.vacuum_validation import _finite


def radiative_cooling_linearized(
    *,
    heat_capacity_j_per_k: float = 500.0,
    emissivity: float = 0.9,
    area_m2: float = 0.1,
    t_env_k: float = 300.0,
) -> dict[str, float]:
    """Return linearized radiative conductance and relaxation time near T_env."""
    c_th = _finite(heat_capacity_j_per_k, "heat_capacity_j_per_k", positive=True)
    eps = _finite(emissivity, "emissivity", positive=True)
    if eps > 1.0:
        raise ValueError("emissivity must be <= 1")
    area = _finite(area_m2, "area_m2", positive=True)
    t_env = _finite(t_env_k, "t_env_k", positive=True)

    g_rad = 4.0 * eps * STEFAN_BOLTZMANN * area * (t_env**3)
    tau = c_th / g_rad
    return {
        "radiative_conductance_w_per_k": g_rad,
        "tau_linear_s": tau,
        "t_env_k": t_env,
    }
