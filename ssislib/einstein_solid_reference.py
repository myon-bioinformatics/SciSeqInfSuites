"""Independent Einstein-solid thermodynamic closed-form reference (stdlib only).

SI units: kelvin (K), mole (mol), joule (J), joule per kelvin (J/K). The gas
constant is reused from ``exam_science_common.R_GAS``.

The exam solver ``einstein_solid_heat_capacity`` calls this module.

Sign conventions
----------------
- Temperature, Einstein temperature, and mole amount are positive.
- Thermal energy uses ``3 n R θ / expm1(θ / T)``. When ``θ / T > 500``,
  the thermal energy and heat capacity are returned as 0, matching the
  previous exam solver.
- Zero-point energy is ``(3/2) n R θ``. Internal energy is the sum of
  zero-point and thermal energy.
- Heat capacity approaches the Dulong–Petit limit ``3 n R``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite

__all__ = ("einstein_solid_state",)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def einstein_solid_state(
    temperature_k: float,
    einstein_temp_k: float = 240.0,
    moles: float = 1.0,
) -> dict[str, float]:
    """Return Einstein-solid internal energy, heat capacity, and Dulong–Petit ratio."""
    temp = _finite(temperature_k, "temperature_k", positive=True)
    theta = _finite(einstein_temp_k, "einstein_temp_k", positive=True)
    n_mol = _finite(moles, "moles", positive=True)
    x = theta / temp
    if x > 500.0:
        cv = 0.0
        u_thermal = 0.0
    else:
        ex = math.exp(x)
        ex_m1 = math.expm1(x)
        cv = 3.0 * n_mol * R_GAS * (x * x) * (ex / (ex_m1 * ex_m1))
        u_thermal = (3.0 * n_mol * R_GAS * theta) / ex_m1
    u_zero = 1.5 * n_mol * R_GAS * theta
    dulong_petit = 3.0 * n_mol * R_GAS
    return {
        "heat_capacity_j_k": _finite_result(cv, "heat_capacity_j_k"),
        "dulong_petit_limit_j_k": _finite_result(dulong_petit, "dulong_petit_limit_j_k"),
        "dulong_petit_fraction": _finite_result(cv / dulong_petit, "dulong_petit_fraction"),
        "internal_energy_j": _finite_result(u_zero + u_thermal, "internal_energy_j"),
    }
