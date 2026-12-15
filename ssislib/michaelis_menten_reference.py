"""Independent analytic reference for Michaelis-Menten enzyme kinetics (stdlib only).

Uses the exact separated-variables integral:
t(S) = ((S0 - S) + K_m * ln(S0 / S)) / V_max
and inverts it by monotone bisection to return exact S(t) and P(t) = S0 - S(t).
"""

from __future__ import annotations

import math

from ssislib.math_primitives import hill_saturation
from ssislib.vacuum_validation import _finite


def michaelis_menten_time_to(
    target_s: float,
    *,
    s0: float = 1.0,
    v_max: float = 0.5,
    k_m: float = 0.2,
) -> float:
    """Return exact time ``t(S)`` required for substrate to drop from ``s0`` to ``target_s``."""
    s_init = _finite(s0, "s0", positive=True)
    s_tgt = _finite(target_s, "target_s", positive=True)
    if s_tgt > s_init:
        raise ValueError("target_s must be <= s0")
    vm = _finite(v_max, "v_max", positive=True)
    km = _finite(k_m, "k_m", positive=True)
    return ((s_init - s_tgt) + km * math.log(s_init / s_tgt)) / vm


def michaelis_menten_state(
    time_s: float,
    *,
    s0: float = 1.0,
    v_max: float = 0.5,
    k_m: float = 0.2,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Return exact substrate S(t), product P(t), and reaction rate v(t) at ``time_s``."""
    t = _finite(time_s, "time_s", nonnegative=True)
    s_init = _finite(s0, "s0", positive=True)
    vm = _finite(v_max, "v_max", positive=True)
    km = _finite(k_m, "k_m", positive=True)
    eps = _finite(tol, "tol", positive=True)

    if t == 0.0:
        s_val = s_init
    else:
        lo = 1e-15 * s_init
        while michaelis_menten_time_to(lo, s0=s_init, v_max=vm, k_m=km) < t:
            lo *= 0.1
        hi = s_init
        while hi - lo > eps * s_init:
            mid = 0.5 * (lo + hi)
            if michaelis_menten_time_to(mid, s0=s_init, v_max=vm, k_m=km) > t:
                lo = mid
            else:
                hi = mid
        s_val = 0.5 * (lo + hi)

    return {
        "time_s": t,
        "substrate": s_val,
        "product": s_init - s_val,
        "rate": vm * hill_saturation(s_val, km),
    }
