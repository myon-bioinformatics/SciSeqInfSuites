"""Closed-form two-stage central dogma (mRNA + protein) gene expression reference."""

import math

from ssislib.vacuum_validation import _finite


def gene_expression_state(
    time_s: float,
    *,
    alpha_m: float = 2.0,
    gamma_m: float = 0.5,
    alpha_p: float = 3.0,
    gamma_p: float = 0.2,
    m0: float = 0.0,
    p0: float = 0.0,
) -> dict[str, float]:
    """Return exact mRNA M(t), protein P(t), and steady-state levels."""
    t = _finite(time_s, "time_s", nonnegative=True)
    am = _finite(alpha_m, "alpha_m", nonnegative=True)
    gm = _finite(gamma_m, "gamma_m", positive=True)
    ap = _finite(alpha_p, "alpha_p", nonnegative=True)
    gp = _finite(gamma_p, "gamma_p", positive=True)
    init_m = _finite(m0, "m0", nonnegative=True)
    init_p = _finite(p0, "p0", nonnegative=True)

    m_ss = am / gm
    p_ss = (ap * m_ss) / gp
    dm0 = init_m - m_ss
    m_t = m_ss + dm0 * math.exp(-gm * t)

    if abs(gm - gp) <= 1e-12:
        p_t = p_ss + ((init_p - p_ss) + ap * dm0 * t) * math.exp(-gp * t)
    else:
        c_m = (ap * dm0) / (gp - gm)
        c_p = (init_p - p_ss) - c_m
        p_t = p_ss + c_m * math.exp(-gm * t) + c_p * math.exp(-gp * t)

    return {
        "time_s": t,
        "mrna": m_t,
        "protein": p_t,
        "mrna_steady": m_ss,
        "protein_steady": p_ss,
    }
