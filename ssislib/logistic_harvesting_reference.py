"""Closed-form logistic harvesting and Maximum Sustainable Yield (MSY) reference."""

from ssislib.vacuum_validation import _finite


def logistic_msy_equilibrium(
    *,
    r: float = 0.8,
    carrying_capacity: float = 1000.0,
    harvest_rate: float = 0.3,
) -> dict[str, float | bool]:
    """Return MSY, steady-state biomass, sustainable yield, and overfishing flag."""
    rate = _finite(r, "r", positive=True)
    cap = _finite(carrying_capacity, "carrying_capacity", positive=True)
    h = _finite(harvest_rate, "harvest_rate", nonnegative=True)

    h_msy = 0.5 * rate
    msy = 0.25 * rate * cap
    if h >= rate:
        n_steady = 0.0
    else:
        n_steady = cap * (1.0 - h / rate)
    yield_steady = h * n_steady

    return {
        "msy_harvest_rate": h_msy,
        "msy_yield": msy,
        "n_steady": n_steady,
        "yield_steady": yield_steady,
        "is_collapsed": h >= rate,
        "is_overfished": h > h_msy,
    }
