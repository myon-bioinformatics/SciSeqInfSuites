"""Closed-form analytic reference for autocatalytic reaction A + B -> 2B."""

import math

from ssislib.vacuum_validation import _finite


def autocatalytic_reaction_state(
    time_s: float,
    *,
    a0: float = 1.0,
    b0: float = 0.05,
    k: float = 0.8,
) -> dict[str, float]:
    """Return exact [A](t), [B](t), rate, and peak-rate time for A + B -> 2B."""
    t = _finite(time_s, "time_s", nonnegative=True)
    init_a = _finite(a0, "a0", positive=True)
    init_b = _finite(b0, "b0", positive=True)
    rate_k = _finite(k, "k", positive=True)

    total = init_a + init_b
    ratio = init_a / init_b
    b_conc = total / (1.0 + ratio * math.exp(-rate_k * total * t))
    a_conc = total - b_conc
    rate = rate_k * a_conc * b_conc
    t_peak = math.log(ratio) / (rate_k * total) if init_a > init_b else 0.0

    return {
        "time_s": t,
        "a": a_conc,
        "b": b_conc,
        "rate": rate,
        "t_peak_rate_s": t_peak,
    }
