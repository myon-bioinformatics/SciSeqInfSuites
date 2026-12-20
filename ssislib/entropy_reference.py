"""Independent reversible entropy closed-form reference (stdlib only).

SI units: joule (J), kelvin (K), joule per kelvin (J/K), mole (mol), cubic
metre (m³). The gas constant is reused from ``exam_science_common.R_GAS``.

Two-body contact entropy production stays in ``two_body_thermal_reference``.
Carnot efficiency stays in ``thermal_reference``. This module exposes the
reversible entropy change and the ideal-gas entropy state function.

Sign conventions
----------------
- Reversible heat ``Q_rev`` is absorbed by the system when positive.
- ``ΔS = Q_rev / T`` with ``T > 0``.
- Ideal-gas entropy change uses molar ``C_V``:
  ``ΔS = n C_V ln(T2/T1) + n R ln(V2/V1)``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite

__all__ = (
    "ideal_gas_entropy_change",
    "reversible_entropy_change",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def reversible_entropy_change(heat_j: float, temperature_k: float) -> float:
    """Return reversible entropy change ``ΔS = Q_rev / T`` [J/K]."""
    heat = _finite(heat_j, "heat_j")
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    return _finite_result(heat / temperature, "reversible_entropy_change")


def ideal_gas_entropy_change(
    n_mol: float,
    molar_cv_j_per_mol_k: float,
    temperature1_k: float,
    temperature2_k: float,
    volume1_m3: float,
    volume2_m3: float,
) -> float:
    """Return ideal-gas entropy change [J/K] from T and V."""
    n = _finite(n_mol, "n_mol", positive=True)
    cv = _finite(molar_cv_j_per_mol_k, "molar_cv_j_per_mol_k", positive=True)
    t1 = _finite(temperature1_k, "temperature1_k", positive=True)
    t2 = _finite(temperature2_k, "temperature2_k", positive=True)
    v1 = _finite(volume1_m3, "volume1_m3", positive=True)
    v2 = _finite(volume2_m3, "volume2_m3", positive=True)
    delta_s = n * cv * math.log(t2 / t1) + n * R_GAS * math.log(v2 / v1)
    return _finite_result(delta_s, "ideal_gas_entropy_change")
