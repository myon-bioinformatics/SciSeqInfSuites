"""Closed-form equilibrium, invariant, and small-oscillation reference for Lotka-Volterra."""

import math

from ssislib.vacuum_validation import _finite


def predator_prey_invariant(
    *,
    alpha: float = 1.0,
    beta: float = 0.1,
    gamma: float = 1.5,
    delta: float = 0.075,
    prey: float = 20.0,
    predator: float = 5.0,
) -> dict[str, float]:
    """Return equilibrium populations, conserved first integral V, and small-oscillation period."""
    a = _finite(alpha, "alpha", positive=True)
    b = _finite(beta, "beta", positive=True)
    g = _finite(gamma, "gamma", positive=True)
    d = _finite(delta, "delta", positive=True)
    x = _finite(prey, "prey", positive=True)
    y = _finite(predator, "predator", positive=True)

    prey_eq = g / d
    predator_eq = a / b
    invariant = d * x - g * math.log(x) + b * y - a * math.log(y)
    omega = math.sqrt(a * g)
    period = (2.0 * math.pi) / omega

    return {
        "prey_eq": prey_eq,
        "predator_eq": predator_eq,
        "invariant_v": invariant,
        "small_osc_omega_rad_s": omega,
        "small_osc_period_s": period,
    }
