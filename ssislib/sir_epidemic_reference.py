"""Closed-form thresholds and first-integral invariant for the SIR epidemic model."""

import math

from ssislib.math_primitives import log1p_ramp
from ssislib.vacuum_validation import _finite


def sir_epidemic_thresholds(
    *,
    population: float = 1000.0,
    beta: float = 0.4,
    gamma: float = 0.1,
    s0: float = 990.0,
    i0: float = 10.0,
) -> dict[str, float]:
    """Return R0, herd-immunity threshold, exact peak infected count, and first integral."""
    n_pop = _finite(population, "population", positive=True)
    b_rate = _finite(beta, "beta", positive=True)
    g_rate = _finite(gamma, "gamma", positive=True)
    init_s = _finite(s0, "s0", positive=True)
    init_i = _finite(i0, "i0", positive=True)
    if init_s + init_i > n_pop + 1e-9:
        raise ValueError("s0 + i0 must not exceed population")

    r0 = b_rate / g_rate
    s_threshold = n_pop / r0
    invariant = init_i + init_s - s_threshold * math.log(init_s)

    if init_s > s_threshold:
        peak_i = init_i + s_threshold * log1p_ramp((init_s - s_threshold) / s_threshold)
    else:
        peak_i = init_i

    return {
        "r0": r0,
        "s_peak_threshold": s_threshold,
        "peak_infected": peak_i,
        "invariant_c": invariant,
    }
