"""Closed-form analytic reference for two-body thermal contact and entropy production."""

import math

from ssislib.math_primitives import relaxation_weights
from ssislib.vacuum_validation import _finite


def two_body_thermal_state(
    time_s: float,
    *,
    c1_j_per_k: float = 100.0,
    c2_j_per_k: float = 200.0,
    conductance_w_per_k: float = 15.0,
    t1_0_k: float = 360.0,
    t2_0_k: float = 300.0,
) -> dict[str, float]:
    """Return exact temperatures, relaxation time, and total entropy production at time_s."""
    t = _finite(time_s, "time_s", nonnegative=True)
    c1 = _finite(c1_j_per_k, "c1_j_per_k", positive=True)
    c2 = _finite(c2_j_per_k, "c2_j_per_k", positive=True)
    cond = _finite(conductance_w_per_k, "conductance_w_per_k", positive=True)
    t1_0 = _finite(t1_0_k, "t1_0_k", positive=True)
    t2_0 = _finite(t2_0_k, "t2_0_k", positive=True)

    t_eq = (c1 * t1_0 + c2 * t2_0) / (c1 + c2)
    tau = (c1 * c2) / (cond * (c1 + c2))
    weights = relaxation_weights(t / tau)
    rise = weights[1]
    t1 = math.sumprod((t1_0, t_eq), weights)
    t2 = math.sumprod((t2_0, t_eq), weights)
    entropy_prod = c1 * math.log1p(((t_eq - t1_0) / t1_0) * rise) + c2 * math.log1p(((t_eq - t2_0) / t2_0) * rise)

    return {
        "time_s": t,
        "t_eq_k": t_eq,
        "tau_s": tau,
        "t1_k": t1,
        "t2_k": t2,
        "entropy_production_j_per_k": entropy_prod,
    }
