"""Exact weak monoprotic acid equilibrium reference including water autoprotolysis."""

import math

from ssislib.math_primitives import quadratic_largest_nonneg_root
from ssislib.vacuum_validation import _finite


def weak_acid_ph(
    *,
    concentration_m: float = 0.1,
    k_a: float = 1.8e-5,
    k_w: float = 1.0e-14,
) -> dict[str, float]:
    """Solve [H+]^3 + Ka[H+]^2 - (Ka*Ca + Kw)[H+] - Ka*Kw = 0 and return pH & ionization."""
    ca = _finite(concentration_m, "concentration_m", positive=True)
    ka = _finite(k_a, "k_a", positive=True)
    kw = _finite(k_w, "k_w", positive=True)

    # Start from cancellation-free quadratic approximation (neglecting water autoprotolysis)
    h = quadratic_largest_nonneg_root(1.0, ka, -(ka * ca))
    h = max(h, math.sqrt(kw))

    c2 = ka
    c1 = -(ka * ca + kw)
    c0 = -(ka * kw)
    for _ in range(50):
        f_val = ((h + c2) * h + c1) * h + c0
        df_val = (3.0 * h + 2.0 * c2) * h + c1
        step = f_val / df_val
        h = max(1e-16, h - step)
        if abs(step) <= 1e-15 * h:
            break

    oh = kw / h
    alpha = (h - oh) / ca
    return {
        "h_plus_m": h,
        "oh_minus_m": oh,
        "ph": -math.log10(h),
        "degree_of_ionization": alpha,
    }
