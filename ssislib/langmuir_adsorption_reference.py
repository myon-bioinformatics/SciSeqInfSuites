"""Closed-form Langmuir adsorption isotherm and first-order relaxation reference."""

import math

from ssislib.math_primitives import first_order_relaxation
from ssislib.vacuum_validation import _finite


def langmuir_adsorption_state(
    time_s: float,
    *,
    pressure_pa: float = 100.0,
    k_ads_per_pa_s: float = 0.02,
    k_des_per_s: float = 0.5,
    theta0: float = 0.0,
) -> dict[str, float]:
    """Return equilibrium coverage theta_eq, relaxation tau, and coverage theta(t)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    p = _finite(pressure_pa, "pressure_pa", nonnegative=True)
    ka = _finite(k_ads_per_pa_s, "k_ads_per_pa_s", positive=True)
    kd = _finite(k_des_per_s, "k_des_per_s", positive=True)
    th0 = _finite(theta0, "theta0", nonnegative=True)
    if th0 > 1.0:
        raise ValueError("theta0 must be <= 1.0")

    k_eq = ka / kd
    theta_eq = (k_eq * p) / (1.0 + k_eq * p)
    rate = ka * p + kd
    tau = 1.0 / rate
    theta_t = first_order_relaxation(th0, theta_eq, rate, t)

    return {
        "time_s": t,
        "equilibrium_constant_per_pa": k_eq,
        "theta_eq": theta_eq,
        "tau_s": tau,
        "theta": theta_t,
    }
