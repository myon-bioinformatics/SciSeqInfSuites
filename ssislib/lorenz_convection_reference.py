"""Closed-form fixed-point and Hopf-bifurcation reference for Lorenz atmospheric convection."""

import math

from ssislib.vacuum_validation import _finite


def lorenz_fixed_points(
    *,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> dict[str, float | bool]:
    """Return convective fixed point, Hopf threshold rho_H, and phase-space divergence."""
    sig = _finite(sigma, "sigma", positive=True)
    r = _finite(rho, "rho", positive=True)
    b = _finite(beta, "beta", positive=True)

    div_f = -(sig + 1.0 + b)
    if r > 1.0:
        x_star = math.sqrt(b * (r - 1.0))
        z_star = r - 1.0
    else:
        x_star = 0.0
        z_star = 0.0

    if sig > b + 1.0:
        rho_hopf = (sig * (sig + b + 3.0)) / (sig - b - 1.0)
        is_chaotic_regime = r > rho_hopf
    else:
        rho_hopf = math.inf
        is_chaotic_regime = False

    return {
        "x_convective_star": x_star,
        "z_convective_star": z_star,
        "phase_space_divergence": div_f,
        "rho_hopf": rho_hopf,
        "is_beyond_hopf": is_chaotic_regime,
    }
