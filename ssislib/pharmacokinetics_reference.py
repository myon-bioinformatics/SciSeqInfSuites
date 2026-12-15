"""Closed-form two-compartment linear pharmacokinetics (central + peripheral) reference."""

import math

from ssislib.math_primitives import exp_diff_ratio, quadratic_positive_roots
from ssislib.vacuum_validation import _finite


def two_compartment_pk_state(
    time_h: float,
    *,
    dose_mg: float = 100.0,
    k12_per_h: float = 0.4,
    k21_per_h: float = 0.2,
    ke_per_h: float = 0.3,
) -> dict[str, float]:
    """Return analytic central A1(t), peripheral A2(t), and total AUC = dose / ke."""
    t = _finite(time_h, "time_h", nonnegative=True)
    dose = _finite(dose_mg, "dose_mg", nonnegative=True)
    k12 = _finite(k12_per_h, "k12_per_h", nonnegative=True)
    k21 = _finite(k21_per_h, "k21_per_h", nonnegative=True)
    ke = _finite(ke_per_h, "ke_per_h", positive=True)

    s = k12 + k21 + ke
    beta, alpha = quadratic_positive_roots(s, k21 * ke)
    diff_exp = exp_diff_ratio(alpha, beta, t)
    a1 = dose * (math.exp(-beta * t) - (alpha - k21) * diff_exp)
    a2 = dose * k12 * diff_exp

    return {
        "time_h": t,
        "central_mg": a1,
        "peripheral_mg": a2,
        "eliminated_mg": dose - a1 - a2,
        "alpha_per_h": alpha,
        "beta_per_h": beta,
        "auc_total_mg_h": dose / ke,
    }
