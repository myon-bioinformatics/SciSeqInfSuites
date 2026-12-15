"""Closed-form glacial isostatic rebound viscoelastic relaxation reference."""

import math

from ssislib.math_primitives import first_order_relaxation
from ssislib.vacuum_validation import _finite


def isostatic_rebound_state(
    time_s: float,
    *,
    ice_thickness_m: float = 2000.0,
    ice_density_kg_m3: float = 917.0,
    mantle_density_kg_m3: float = 3300.0,
    relaxation_tau_s: float = 1.2e11,
) -> dict[str, float]:
    """Return initial Airy depression w0, remaining depression w(t), and uplift rate."""
    t = _finite(time_s, "time_s", nonnegative=True)
    h_ice = _finite(ice_thickness_m, "ice_thickness_m", nonnegative=True)
    rho_i = _finite(ice_density_kg_m3, "ice_density_kg_m3", positive=True)
    rho_m = _finite(mantle_density_kg_m3, "mantle_density_kg_m3", positive=True)
    tau = _finite(relaxation_tau_s, "relaxation_tau_s", positive=True)

    w0 = (rho_i / rho_m) * h_ice
    w_t = first_order_relaxation(w0, 0.0, 1.0 / tau, t)
    uplift_m = w0 * (-math.expm1(-t / tau))
    uplift_rate = w_t / tau

    return {
        "time_s": t,
        "initial_depression_m": w0,
        "depression_m": w_t,
        "uplift_m": uplift_m,
        "uplift_rate_mps": uplift_rate,
    }
