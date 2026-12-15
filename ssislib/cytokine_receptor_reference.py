"""Closed-form cytokine-receptor binding, dissociation, and receptor-mediated clearance reference."""

from ssislib.math_primitives import hill_saturation
from ssislib.vacuum_validation import _finite


def cytokine_receptor_steady_state(
    *,
    production_rate: float = 0.5,
    plasma_clearance_rate: float = 0.1,
    k_on: float = 0.2,
    k_off: float = 0.4,
    r_total: float = 10.0,
    internalization_rate: float = 0.15,
) -> dict[str, float]:
    """Return Kd, receptor occupancy, turnover rate, and receptor-mediated free cytokine level."""
    prod = _finite(production_rate, "production_rate", nonnegative=True)
    delta = _finite(plasma_clearance_rate, "plasma_clearance_rate", positive=True)
    kon = _finite(k_on, "k_on", positive=True)
    koff = _finite(k_off, "k_off", nonnegative=True)
    rtot = _finite(r_total, "r_total", positive=True)
    kint = _finite(internalization_rate, "internalization_rate", positive=True)

    kd = koff / kon
    c_star = prod / delta
    occupancy = hill_saturation(c_star, kd) if kd > 0.0 else (1.0 if c_star > 0.0 else 0.0)
    cr_star = rtot * occupancy
    turnover_rate = koff * cr_star

    # When clearance is dominated by receptor internalization k_int * [CR] = prod:
    max_int_capacity = kint * rtot
    if prod < max_int_capacity:
        c_receptor_cleared = (kd * prod) / (max_int_capacity - prod)
    else:
        c_receptor_cleared = float("inf")

    return {
        "kd": kd,
        "free_cytokine_steady": c_star,
        "receptor_occupancy": occupancy,
        "complex_steady": cr_star,
        "dissociation_turnover_rate": turnover_rate,
        "free_cytokine_if_receptor_cleared": c_receptor_cleared,
    }
