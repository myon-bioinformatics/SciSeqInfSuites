"""Closed-form analytic reference for consecutive first-order reactions A -> B -> C."""

import math

from ssislib.vacuum_validation import _finite


def consecutive_reaction_state(
    time_s: float,
    *,
    a0: float = 1.0,
    k1: float = 0.8,
    k2: float = 0.3,
) -> dict[str, float]:
    """Return exact [A], [B], [C] concentrations and peak intermediate B info."""
    t = _finite(time_s, "time_s", nonnegative=True)
    init_a = _finite(a0, "a0", positive=True)
    rate1 = _finite(k1, "k1", positive=True)
    rate2 = _finite(k2, "k2", positive=True)

    a_conc = init_a * math.exp(-rate1 * t)
    if abs(rate1 - rate2) <= 1e-12:
        b_conc = init_a * rate1 * t * math.exp(-rate1 * t)
        t_b_max = 1.0 / rate1
        b_max = init_a * math.exp(-1.0)
    else:
        b_conc = init_a * (rate1 / (rate2 - rate1)) * (math.exp(-rate1 * t) - math.exp(-rate2 * t))
        t_b_max = math.log(rate1 / rate2) / (rate1 - rate2)
        b_max = init_a * ((rate2 / rate1) ** (rate2 / (rate1 - rate2)))
    c_conc = init_a - a_conc - b_conc

    return {
        "time_s": t,
        "a": a_conc,
        "b": b_conc,
        "c": c_conc,
        "t_b_max_s": t_b_max,
        "b_max": b_max,
    }
