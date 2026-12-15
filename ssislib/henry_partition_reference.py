"""Closed-form two-phase Henry's law gas-liquid mass transfer reference."""

import math

from ssislib.math_primitives import first_order_relaxation
from ssislib.vacuum_validation import _finite


def henry_partition_state(
    time_s: float,
    *,
    vol_gas_l: float = 2.0,
    vol_liq_l: float = 1.0,
    henry_h: float = 0.5,
    k_transfer_per_s: float = 0.4,
    c_gas_0: float = 1.0,
    c_liq_0: float = 0.0,
) -> dict[str, float]:
    """Return exact gas/liquid concentrations and equilibrium values at time_s."""
    t = _finite(time_s, "time_s", nonnegative=True)
    vg = _finite(vol_gas_l, "vol_gas_l", positive=True)
    vl = _finite(vol_liq_l, "vol_liq_l", positive=True)
    h = _finite(henry_h, "henry_h", positive=True)
    k = _finite(k_transfer_per_s, "k_transfer_per_s", positive=True)
    cg0 = _finite(c_gas_0, "c_gas_0", nonnegative=True)
    cl0 = _finite(c_liq_0, "c_liq_0", nonnegative=True)

    m_tot = vg * cg0 + vl * cl0
    cl_eq = m_tot / (vg * h + vl)
    cg_eq = h * cl_eq
    rate_eff = k * (1.0 + vl / (vg * h))

    cl = first_order_relaxation(cl0, cl_eq, rate_eff, t)
    cg = (m_tot - vl * cl) / vg

    return {
        "time_s": t,
        "c_gas": cg,
        "c_liq": cl,
        "c_gas_eq": cg_eq,
        "c_liq_eq": cl_eq,
        "tau_s": 1.0 / rate_eff,
    }
