"""Independent Daniell cell electrochemistry & partition reference (stdlib only).

Provides closed-form Nernst EMF, Faraday stoichiometry, and partition-regime
classification for a Zn | ZnSO4 || CuSO4 | Cu Daniell cell. Does not run a
time-stepping transport simulation.
"""

import math

from ssislib.vacuum_validation import _finite

FARADAY_C_PER_MOL = 96485.33212
GAS_CONSTANT_J_PER_MOL_K = 8.314462618
E0_ZN_V = -0.7618
E0_CU_V = 0.3419
E0_CELL_V = E0_CU_V - E0_ZN_V  # 1.1037 V at 25 °C


def nernst_emf(zn_molarity=1.0, cu_molarity=1.0, temp_c=25.0):
    """Return ideal-solution EMF [V] (n = 2; activities approximated by molarity).

    Standard potentials are held at their 25 °C values. This is not a
    loaded terminal voltage or an activity-coefficient model.
    """
    zn = _finite(zn_molarity, "zn_molarity", positive=True)
    cu = _finite(cu_molarity, "cu_molarity", positive=True)
    temp_k = _finite(temp_c, "temp_c") + 273.15
    if temp_k <= 0:
        raise ValueError("temperature must be above absolute zero")
    return _finite(E0_CELL_V - (GAS_CONSTANT_J_PER_MOL_K / (2.0 * FARADAY_C_PER_MOL)) * temp_k * (math.log(zn) - math.log(cu)), "emf_v")


def faraday_stoichiometry(current_a, duration_s):
    """Return charge [C] and molar amounts [mol] for steady external current."""
    current = _finite(current_a, "current_a", nonnegative=True)
    duration = _finite(duration_s, "duration_s", nonnegative=True)
    return faraday_from_charge(current * duration)


def faraday_from_charge(charge_c):
    """Convert nonnegative external charge [C] into stoichiometric amounts [mol]."""
    charge_c = _finite(charge_c, "charge_c", nonnegative=True)
    electrons_mol = charge_c / FARADAY_C_PER_MOL
    metal_mol = 0.5 * electrons_mol
    return {
        "charge_c": charge_c,
        "electrons_mol": electrons_mol,
        "zn_dissolved_mol": metal_mol,
        "cu_deposited_mol": metal_mol,
        "divalent_ion_balance_mol": metal_mol,
    }


def reaction_capacity(zn_metal_mol, cu_ion_mol):
    """Stoichiometric upper bound, not a prediction of delivered charge.

    Assumes Zn + Cu2+ -> Zn2+ + Cu; no side reactions. A separator,
    kinetics or voltage cutoff can reduce the usable external capacity.
    """
    zn = _finite(zn_metal_mol, "zn_metal_mol", nonnegative=True)
    cu = _finite(cu_ion_mol, "cu_ion_mol", nonnegative=True)
    extent = min(zn, cu)
    return {"reaction_mol": extent,
            "charge_c": _finite(extent * (2.0 * FARADAY_C_PER_MOL), "charge_c")}


def partition_regime(kind):
    """Return analytic behavior of the three Daniell cell separator regimes."""
    regimes = {
        "none": {
            "kind": "none",
            "allows_bulk_mixing": True,
            "allows_ion_migration": True,
            "sustained_external_current": False,
            "reason": "Cu2+ reaches the Zn electrode directly and accepts electrons locally (short-circuit).",
        },
        "impermeable": {
            "kind": "impermeable",
            "allows_bulk_mixing": False,
            "allows_ion_migration": False,
            "sustained_external_current": False,
            "reason": "No ion migration across the wall; charge buildup halts external current.",
        },
        "porous": {
            "kind": "porous",
            "allows_bulk_mixing": False,
            "allows_ion_migration": True,
            "sustained_external_current": True,
            "reason": "Porous plate suppresses Cu2+ mixing while passing SO4^2- and Zn2+ to keep neutrality.",
        },
    }
    if kind not in regimes:
        raise ValueError(f"unknown partition kind: {kind!r}")
    return dict(regimes[kind])
