"""Closed-form Donnan membrane equilibrium concentrations and Nernst potential."""

import math

from ssislib.exam_science_common import FARADAY_C_PER_MOL, R_GAS
from ssislib.math_primitives import quadratic_largest_nonneg_root
from ssislib.vacuum_validation import _finite


def donnan_equilibrium_state(
    *,
    c_out_mol_l: float = 0.1,
    z_p_conc_eq_l: float = 0.05,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """Return equilibrium [M+]_in, [A-]_in, Donnan ratio r, and membrane potential V."""
    c_out = _finite(c_out_mol_l, "c_out_mol_l", positive=True)
    zp = _finite(z_p_conc_eq_l, "z_p_conc_eq_l", nonnegative=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)

    a_in = quadratic_largest_nonneg_root(1.0, zp, -(c_out * c_out))
    m_in = a_in + zp
    ratio = m_in / c_out
    v_donnan = -(R_GAS * temp / FARADAY_C_PER_MOL) * math.log(ratio)

    return {
        "m_in_mol_l": m_in,
        "a_in_mol_l": a_in,
        "donnan_ratio": ratio,
        "donnan_potential_v": v_donnan,
        "osmotic_excess_mol_l": m_in + a_in - 2.0 * c_out,
    }
