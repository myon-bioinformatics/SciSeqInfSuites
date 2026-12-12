"""Closed-form asymptotic reference for the Van der Pol self-sustained oscillator."""

import math

from ssislib.vacuum_validation import _finite


def van_der_pol_reference(
    *,
    mu: float = 1.0,
) -> dict[str, float]:
    """Return small-amplitude growth rate, limit-cycle amplitude, and relaxation period estimate."""
    mu_val = _finite(mu, "mu", positive=True)
    growth_rate = 0.5 * mu_val
    limit_amplitude = 2.0
    relaxation_period = (3.0 - 2.0 * math.log(2.0)) * mu_val
    return {
        "mu": mu_val,
        "small_amplitude_growth_rate": growth_rate,
        "limit_cycle_amplitude": limit_amplitude,
        "relaxation_period_estimate_s": relaxation_period,
    }
