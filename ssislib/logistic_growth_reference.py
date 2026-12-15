"""Closed-form analytic reference for logistic population growth."""

from ssislib.math_primitives import logistic_curve
from ssislib.vacuum_validation import _finite


def logistic_growth_state(
    time_s: float,
    *,
    n0: float = 10.0,
    r: float = 0.6,
    carrying_capacity: float = 100.0,
) -> dict[str, float]:
    """Return exact population N(t), growth rate dN/dt, and inflection time."""
    t = _finite(time_s, "time_s", nonnegative=True)
    init_n = _finite(n0, "n0", positive=True)
    rate = _finite(r, "r", positive=True)
    cap = _finite(carrying_capacity, "carrying_capacity", positive=True)

    n_t, t_inflection = logistic_curve(init_n, cap, rate, t)
    dndt = rate * n_t * (1.0 - n_t / cap)

    return {
        "time_s": t,
        "population": n_t,
        "growth_rate": dndt,
        "t_inflection_s": t_inflection,
    }
