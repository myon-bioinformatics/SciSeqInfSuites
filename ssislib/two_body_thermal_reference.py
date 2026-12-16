"""Closed-form analytic reference for two-body thermal contact and entropy production."""

import math

from ssislib.math_primitives import log1p_ramp, normalized_pair, relaxation_weights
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

    w1, w2, reduced = normalized_pair(c1, c2)
    delta = t1_0 - t2_0
    t_eq = t1_0 - w2 * delta if c1 >= c2 else t2_0 + w1 * delta
    tau = reduced / cond
    weights = relaxation_weights(t / tau)
    decay, rise = weights
    t1 = math.sumprod((t1_0, t_eq), weights)
    t2 = math.sumprod((t2_0, t_eq), weights)
    # For u = T_initial/T_final - 1, log(T_final/T_initial) = ramp(u) - u.
    # Combine the linear terms analytically to avoid subtracting two nearly
    # equal entropy changes. Use direct logs when a ratio approaches zero.
    u1 = w2 * delta * rise / t1
    u2 = -w1 * delta * rise / t2
    if min(u1, u2) < -0.5 or max(u1, u2) > 1.0:
        d1 = -w2 * delta * rise / t1_0
        d2 = w1 * delta * rise / t2_0
        log1 = math.log1p(d1) if d1 > -0.5 else math.log(t1) - math.log(t1_0)
        log2 = math.log1p(d2) if d2 > -0.5 else math.log(t2) - math.log(t2_0)
        entropy_prod = c1 * log1 + c2 * log2
    else:
        linear = reduced * (delta / t1) * (delta / t2) * rise * decay
        entropy_prod = math.fsum((linear, c1 * log1p_ramp(u1), c2 * log1p_ramp(u2)))

    return {
        "time_s": t,
        "t_eq_k": t_eq,
        "tau_s": tau,
        "t1_k": t1,
        "t2_k": t2,
        "entropy_production_j_per_k": entropy_prod,
    }
