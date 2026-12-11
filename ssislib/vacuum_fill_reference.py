"""Independent analytic reference for adiabatic filling of a vacuum tank (stdlib only).

By open-system enthalpy conservation (U_final = U_in + P*V = H_in), an ideal
gas with heat capacity ratio ``gamma = C_p / C_v`` entering an initially
evacuated adiabatic vessel from an environment at ``T_in`` settles at
``T_final = gamma * T_in``.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite

KELVIN_OFFSET = 273.15


def adiabatic_vacuum_fill(
    temp_in_k: float,
    *,
    gamma: float = 1.4,
) -> dict[str, float]:
    """Return closed-form final temperature for adiabatic vacuum container filling."""
    t_in = _finite(temp_in_k, "temp_in_k", positive=True)
    gam = _finite(gamma, "gamma", positive=True)
    if gam <= 1.0:
        raise ValueError("gamma must be strictly greater than 1.0")
    t_final = gam * t_in
    return {
        "gamma": gam,
        "temp_in_k": t_in,
        "temp_final_k": t_final,
        "temp_in_c": t_in - KELVIN_OFFSET,
        "temp_final_c": t_final - KELVIN_OFFSET,
    }
