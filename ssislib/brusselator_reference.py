"""Closed-form Brusselator autocatalytic oscillator steady state and Hopf threshold."""

from typing import Any

from ssislib.vacuum_validation import _finite


def brusselator_steady_state(
    *,
    a_conc: float = 1.0,
    b_conc: float = 3.0,
) -> dict[str, Any]:
    """Return Brusselator fixed point (A, B/A), Hopf threshold B_c = 1 + A^2, and stability."""
    a = _finite(a_conc, "a_conc", positive=True)
    b = _finite(b_conc, "b_conc", nonnegative=True)

    x_star = a
    y_star = b / a
    b_hopf = 1.0 + a * a
    trace = b - b_hopf
    det = a * a

    return {
        "x_star": x_star,
        "y_star": y_star,
        "b_hopf": b_hopf,
        "jacobian_trace": trace,
        "jacobian_det": det,
        "is_oscillatory": trace > 0.0,
    }
