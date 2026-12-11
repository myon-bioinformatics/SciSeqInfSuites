"""Closed-form analytic reference for second-order bimolecular reaction A + B -> C."""

import math

from ssislib.vacuum_validation import _finite


def second_order_reaction_state(
    time_s: float,
    *,
    a0: float = 1.0,
    b0: float = 1.5,
    k: float = 0.4,
) -> dict[str, float]:
    """Return exact [A](t), [B](t), [C](t), and reaction rate for A + B -> C."""
    t = _finite(time_s, "time_s", nonnegative=True)
    init_a = _finite(a0, "a0", positive=True)
    init_b = _finite(b0, "b0", positive=True)
    rate_k = _finite(k, "k", positive=True)

    diff = init_b - init_a
    if abs(diff) <= 1e-12:
        a_conc = init_a / (1.0 + init_a * rate_k * t)
        b_conc = a_conc + diff
    else:
        exp_term = math.exp(diff * rate_k * t)
        a_conc = (init_a * diff) / (init_b * exp_term - init_a)
        b_conc = init_b - (init_a - a_conc)

    c_conc = init_a - a_conc
    rate = rate_k * a_conc * b_conc
    return {
        "time_s": t,
        "a": a_conc,
        "b": b_conc,
        "c": c_conc,
        "rate": rate,
    }
