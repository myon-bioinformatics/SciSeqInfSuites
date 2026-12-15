"""Closed-form/exact charge-balance weak-acid strong-base titration reference."""

import math

from ssislib.math_primitives import bisect_root, hill_saturation
from ssislib.vacuum_validation import _finite

K_W = 1.0e-14


def weak_acid_titration_point(
    v_base_ml: float,
    *,
    c_acid_mol_l: float = 0.1,
    v_acid_ml: float = 25.0,
    c_base_mol_l: float = 0.1,
    ka: float = 1.8e-5,
) -> dict[str, float]:
    """Return exact pH from charge balance [H+] + [Na+] = [OH-] + [A-] and equivalence volume."""
    vb = _finite(v_base_ml, "v_base_ml", nonnegative=True)
    ca = _finite(c_acid_mol_l, "c_acid_mol_l", positive=True)
    va = _finite(v_acid_ml, "v_acid_ml", positive=True)
    cb = _finite(c_base_mol_l, "c_base_mol_l", positive=True)
    ka_val = _finite(ka, "ka", positive=True)

    v_tot = va + vb
    ca_eff = (ca * va) / v_tot
    cb_eff = (cb * vb) / v_tot

    def _charge_residual(ph: float) -> float:
        h = 10.0 ** (-ph)
        oh = K_W / h
        a_minus = ca_eff * hill_saturation(ka_val, h)
        return (h + cb_eff) - (oh + a_minus)

    ph_val = bisect_root(_charge_residual, 0.0, 14.0, increasing=False, max_iter=80)

    return {
        "v_base_ml": vb,
        "equivalence_v_base_ml": (ca * va) / cb,
        "pka": -math.log10(ka_val),
        "ph": ph_val,
        "charge_residual": abs(_charge_residual(ph_val)),
    }
