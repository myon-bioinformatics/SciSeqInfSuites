"""Independent analytic reference for adiabatic piston small oscillations (stdlib only).

For an adiabatic ideal gas (ratio gamma) at equilibrium pressure P_eq, volume
V_0 = A * x_0, and piston mass M, small displacements around x_0 oscillate with
effective stiffness k_gas = gamma * P_eq * A / x_0 and period T = 2*pi/omega.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite


def adiabatic_piston_small_oscillation(
    *,
    mass_kg: float = 2.0,
    area_m2: float = 0.01,
    p_eq_pa: float = 1.0e5,
    x0_m: float = 0.25,
    gamma: float = 1.4,
) -> dict[str, float]:
    """Return effective stiffness, angular frequency, and period for small oscillations."""
    m = _finite(mass_kg, "mass_kg", positive=True)
    area = _finite(area_m2, "area_m2", positive=True)
    p_eq = _finite(p_eq_pa, "p_eq_pa", positive=True)
    x0 = _finite(x0_m, "x0_m", positive=True)
    gam = _finite(gamma, "gamma", positive=True)
    if gam <= 1.0:
        raise ValueError("gamma must be strictly greater than 1.0")

    k_gas = (gam * p_eq * area) / x0
    omega = math.sqrt(k_gas / m)
    period = (2.0 * math.pi) / omega
    return {
        "k_gas_n_per_m": k_gas,
        "omega_rad_s": omega,
        "period_s": period,
    }
