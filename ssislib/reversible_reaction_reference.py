"""Closed-form analytic reference for reversible first-order chemical equilibrium A <-> B."""

import math

from ssislib.math_primitives import first_order_relaxation
from ssislib.vacuum_validation import _finite


def reversible_reaction_state(
    time_s: float,
    *,
    a0: float = 1.0,
    b0: float = 0.0,
    kf: float = 0.6,
    kr: float = 0.2,
) -> dict[str, float]:
    """Return exact [A](t), [B](t), equilibrium values, K_eq, and relaxation time."""
    t = _finite(time_s, "time_s", nonnegative=True)
    init_a = _finite(a0, "a0", nonnegative=True)
    init_b = _finite(b0, "b0", nonnegative=True)
    total = init_a + init_b
    if total <= 0.0:
        raise ValueError("a0 + b0 must be > 0")
    k_f = _finite(kf, "kf", positive=True)
    k_r = _finite(kr, "kr", positive=True)

    k_eff = k_f + k_r
    tau = 1.0 / k_eff
    k_eq = k_f / k_r
    a_eq = total * (k_r / k_eff)
    b_eq = total * (k_f / k_eff)

    a_conc = first_order_relaxation(init_a, a_eq, k_eff, t)
    b_conc = total - a_conc

    return {
        "time_s": t,
        "a": a_conc,
        "b": b_conc,
        "a_eq": a_eq,
        "b_eq": b_eq,
        "k_eq": k_eq,
        "tau_s": tau,
    }
