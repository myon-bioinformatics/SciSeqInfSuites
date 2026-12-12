"""Closed-form symmetric fixed-point and bistability reference for a genetic toggle switch."""

from ssislib.vacuum_validation import _finite


def genetic_toggle_symmetric_fixed_point(
    *,
    alpha: float = 4.0,
    hill_n: float = 2.0,
) -> dict[str, float | bool]:
    """Solve u*(1 + u^n) = alpha and check bistability condition via Jacobian eigenvalue."""
    a = _finite(alpha, "alpha", positive=True)
    n = _finite(hill_n, "hill_n", positive=True)

    lo, hi = 0.0, a
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid * (1.0 + (mid**n)) < a:
            lo = mid
        else:
            hi = mid
    u_sym = 0.5 * (lo + hi)
    u_n = u_sym**n
    # At symmetric fixed point u=v, off-diagonal Jacobian magnitude is n * u^n / (1 + u^n)
    slope = (n * u_n) / (1.0 + u_n)
    is_bistable = slope > 1.0

    return {
        "u_symmetric": u_sym,
        "repression_slope": slope,
        "is_bistable": is_bistable,
    }
