"""Closed-form nullcline fixed-point reference for the FitzHugh-Nagumo neuron model."""

from ssislib.vacuum_validation import _finite


def fitzhugh_nagumo_nullcline_equilibrium(
    *,
    a: float = 0.7,
    b: float = 0.8,
    eps: float = 0.08,
    i_ext: float = 0.5,
) -> dict[str, float | bool]:
    """Solve cubic nullcline v - v^3/3 - (v+a)/b + I = 0 and check Hopf oscillation condition."""
    a_val = _finite(a, "a")
    b_val = _finite(b, "b", positive=True)
    eps_val = _finite(eps, "eps", positive=True)
    i_val = _finite(i_ext, "i_ext")

    def _f(v: float) -> float:
        return v - (v**3) / 3.0 - (v + a_val) / b_val + i_val

    lo, hi = -5.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    v_star = 0.5 * (lo + hi)
    w_star = (v_star + a_val) / b_val
    trace = (1.0 - v_star * v_star) - eps_val * b_val
    is_oscillatory = trace > 0.0

    return {
        "v_star": v_star,
        "w_star": w_star,
        "jacobian_trace": trace,
        "is_oscillatory": is_oscillatory,
    }
