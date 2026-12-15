"""Closed-form steady-state and washout reference for a Monod chemostat bioreactor."""

from ssislib.math_primitives import hill_saturation
from ssislib.vacuum_validation import _finite


def chemostat_steady_state(
    *,
    dilution_rate: float = 0.3,
    s_in: float = 2.0,
    mu_max: float = 0.8,
    k_s: float = 0.4,
    yield_y: float = 0.5,
) -> dict[str, float | bool]:
    """Return washout dilution rate and steady-state substrate & biomass concentrations."""
    d = _finite(dilution_rate, "dilution_rate", positive=True)
    sin = _finite(s_in, "s_in", positive=True)
    mumax = _finite(mu_max, "mu_max", positive=True)
    ks = _finite(k_s, "k_s", positive=True)
    y = _finite(yield_y, "yield_y", positive=True)

    d_crit = mumax * hill_saturation(sin, ks)
    is_washout = d >= d_crit
    if is_washout:
        s_star = sin
        x_star = 0.0
    else:
        s_star = (d * ks) / (mumax - d)
        x_star = y * (sin - s_star)

    return {
        "washout_dilution_rate": d_crit,
        "is_washout": is_washout,
        "s_steady": s_star,
        "x_steady": x_star,
    }
