"""Closed-form symmetric fixed-point and bistability reference for a genetic toggle switch."""

from ssislib.math_primitives import bisect_root, hill_saturation
from ssislib.vacuum_validation import _finite


def genetic_toggle_symmetric_fixed_point(
    *,
    alpha: float = 4.0,
    hill_n: float = 2.0,
) -> dict[str, float | bool]:
    """Solve u*(1 + u^n) = alpha and check bistability condition via Jacobian eigenvalue."""
    a = _finite(alpha, "alpha", positive=True)
    n = _finite(hill_n, "hill_n", positive=True)

    u_sym = bisect_root(lambda u: u * (1.0 + (u**n)) - a, 0.0, a, increasing=True, max_iter=80)
    # At symmetric fixed point u=v, off-diagonal Jacobian magnitude is n * u^n / (1 + u^n)
    slope = n * hill_saturation(u_sym, 1.0, n)
    is_bistable = slope > 1.0

    return {
        "u_symmetric": u_sym,
        "repression_slope": slope,
        "is_bistable": is_bistable,
    }
