"""Closed-form Haldane substrate-inhibition enzyme kinetics reference."""

import math

from ssislib.vacuum_validation import _finite


def haldane_optimal_substrate(
    *,
    v_max: float = 1.0,
    k_m: float = 0.2,
    k_si: float = 2.0,
) -> dict[str, float]:
    """Return optimal substrate concentration S_opt and peak achievable rate v_opt."""
    vmax = _finite(v_max, "v_max", positive=True)
    km = _finite(k_m, "k_m", positive=True)
    ksi = _finite(k_si, "k_si", positive=True)

    s_opt = math.sqrt(km * ksi)
    v_opt = vmax / (1.0 + 2.0 * math.sqrt(km / ksi))

    return {
        "s_optimal": s_opt,
        "v_optimal": v_opt,
    }
