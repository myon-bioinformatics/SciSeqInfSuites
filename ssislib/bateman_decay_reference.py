"""Closed-form Bateman two-step radioactive decay chain (A -> B -> C) reference."""

import math

from ssislib.vacuum_validation import _finite


def bateman_two_step_state(
    time_s: float,
    *,
    lambda_a: float = 0.5,
    lambda_b: float = 0.2,
    n_a0: float = 1000.0,
    n_b0: float = 0.0,
    n_c0: float = 0.0,
) -> dict[str, float]:
    """Return analytic populations N_A(t), N_B(t), N_C(t) and B peak time."""
    t = _finite(time_s, "time_s", nonnegative=True)
    la = _finite(lambda_a, "lambda_a", positive=True)
    lb = _finite(lambda_b, "lambda_b", positive=True)
    a0 = _finite(n_a0, "n_a0", nonnegative=True)
    b0 = _finite(n_b0, "n_b0", nonnegative=True)
    c0 = _finite(n_c0, "n_c0", nonnegative=True)

    total0 = a0 + b0 + c0
    n_a = a0 * math.exp(-la * t)
    if abs(lb - la) < 1e-12 * max(la, lb):
        n_b = (b0 + la * a0 * t) * math.exp(-la * t)
        t_peak = max(0.0, (a0 - b0) / (la * a0)) if a0 > 0.0 else 0.0
    else:
        n_b = b0 * math.exp(-lb * t) + a0 * (la / (lb - la)) * (math.exp(-la * t) - math.exp(-lb * t))
        if a0 > 0.0:
            ratio = (lb / la) * (1.0 - (b0 * (lb - la)) / (la * a0))
            t_peak = max(0.0, math.log(ratio) / (lb - la)) if ratio > 0.0 else 0.0
        else:
            t_peak = 0.0
    n_c = total0 - n_a - n_b

    return {
        "time_s": t,
        "n_a": n_a,
        "n_b": n_b,
        "n_c": n_c,
        "total": total0,
        "t_peak_b_s": t_peak,
    }
