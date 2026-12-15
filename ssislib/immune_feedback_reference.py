"""Closed-form immune cell-cytokine positive feedback steady-state reference."""

import math

from ssislib.math_primitives import quadratic_largest_nonneg_root
from ssislib.vacuum_validation import _finite


def immune_cytokine_steady_state(
    *,
    antigen_drive: float = 0.2,
    feedback_gain: float = 1.5,
    k_half: float = 1.0,
    d_effector: float = 0.5,
    cytokine_secretion: float = 1.0,
    d_cytokine: float = 0.8,
) -> dict[str, float]:
    """Return positive steady state (E*, C*) for coupled effector-cytokine feedback."""
    a_drive = _finite(antigen_drive, "antigen_drive", nonnegative=True)
    r_gain = _finite(feedback_gain, "feedback_gain", nonnegative=True)
    k_h = _finite(k_half, "k_half", positive=True)
    d_e = _finite(d_effector, "d_effector", positive=True)
    sigma = _finite(cytokine_secretion, "cytokine_secretion", positive=True)
    d_c = _finite(d_cytokine, "d_cytokine", positive=True)

    coeff_a = (d_e * d_c) / sigma
    coeff_b = coeff_a * k_h - a_drive - r_gain
    coeff_c = -a_drive * k_h
    c_star = quadratic_largest_nonneg_root(coeff_a, coeff_b, coeff_c)
    e_star = (d_c / sigma) * c_star

    return {
        "effector_steady": e_star,
        "cytokine_steady": c_star,
        "amplification_ratio": c_star / max(a_drive, 1e-12) if a_drive > 0.0 else 0.0,
    }
