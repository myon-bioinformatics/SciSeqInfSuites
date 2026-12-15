"""Closed-form Hawk-Dove evolutionary game theory ESS reference."""

from ssislib.vacuum_validation import _finite


def hawk_dove_equilibrium(
    *,
    resource_value_v: float = 4.0,
    fighting_cost_c: float = 6.0,
) -> dict[str, float]:
    """Return mixed ESS Hawk frequency p* = min(1, V/C) and mean equilibrium payoff."""
    v = _finite(resource_value_v, "resource_value_v", positive=True)
    c = _finite(fighting_cost_c, "fighting_cost_c", positive=True)

    p_star = min(1.0, v / c)
    q_star = max(0.0, (c - v) / c)
    w_hawk = p_star * 0.5 * (v - c) + q_star * v
    w_dove = q_star * 0.5 * v
    mean_payoff = p_star * w_hawk + q_star * w_dove

    return {
        "ess_hawk_freq": p_star,
        "ess_dove_freq": q_star,
        "mean_payoff": mean_payoff,
    }
