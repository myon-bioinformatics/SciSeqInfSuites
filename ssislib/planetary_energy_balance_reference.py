"""Closed-form 1-layer greenhouse planetary radiative equilibrium reference."""

from ssislib.blackbody_reference import STEFAN_BOLTZMANN
from ssislib.vacuum_validation import _finite


def planetary_equilibrium_temperature(
    *,
    solar_constant_w_m2: float = 1361.0,
    albedo: float = 0.3,
    greenhouse_emissivity: float = 0.78,
    heat_capacity_j_per_m2_k: float = 2.0e8,
) -> dict[str, float]:
    """Return bare-rock temperature, greenhouse equilibrium temperature, and relaxation time."""
    s0 = _finite(solar_constant_w_m2, "solar_constant_w_m2", positive=True)
    alpha = _finite(albedo, "albedo", nonnegative=True)
    if alpha >= 1.0:
        raise ValueError("albedo must be < 1")
    eps = _finite(greenhouse_emissivity, "greenhouse_emissivity", nonnegative=True)
    if eps > 1.0:
        raise ValueError("greenhouse_emissivity must be <= 1")
    c_s = _finite(heat_capacity_j_per_m2_k, "heat_capacity_j_per_m2_k", positive=True)

    absorbed = 0.25 * s0 * (1.0 - alpha)
    t_bare = (absorbed / STEFAN_BOLTZMANN) ** 0.25
    effective_eps = 1.0 - 0.5 * eps
    t_eq = (absorbed / (effective_eps * STEFAN_BOLTZMANN)) ** 0.25
    tau = c_s / (4.0 * effective_eps * STEFAN_BOLTZMANN * (t_eq**3))

    return {
        "absorbed_flux_w_m2": absorbed,
        "t_bare_k": t_bare,
        "t_eq_k": t_eq,
        "tau_linear_s": tau,
    }
