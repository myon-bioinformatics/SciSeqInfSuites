"""Independent Daniell cell electrochemistry & partition reference (stdlib only).

Provides closed-form Nernst EMF, Faraday stoichiometry, and partition-regime
classification for a Zn | ZnSO4 || CuSO4 | Cu Daniell cell. Does not run a
time-stepping transport simulation.
"""

from ssislib import electrochemistry
from ssislib.vacuum_validation import _finite
E0_ZN_V = -0.7618
E0_CU_V = 0.3419
E0_CELL_V = E0_CU_V - E0_ZN_V  # 1.1037 V at 25 °C


def nernst_emf(zn_molarity=1.0, cu_molarity=1.0, temp_c=25.0):
    """Return ideal-solution EMF [V] (n = 2; activities approximated by molarity).

    Standard potentials are held at their 25 °C values. This is not a
    loaded terminal voltage or an activity-coefficient model.
    """
    temp_k = _finite(temp_c, "temp_c") + 273.15
    log_q = electrochemistry.log_reaction_quotient(
        {"Zn2+": zn_molarity, "Cu2+": cu_molarity}, {"Zn2+": 1, "Cu2+": -1})
    return electrochemistry.nernst_emf(E0_CELL_V, 2, log_q, temperature_k=temp_k)


def _metal_stoichiometry(transfer):
    extent = transfer["reaction_mol"]
    return {"charge_c": transfer["charge_c"], "electrons_mol": transfer["electrons_mol"],
            "zn_dissolved_mol": extent, "cu_deposited_mol": extent,
            "divalent_ion_balance_mol": extent}


def faraday_stoichiometry(current_a, duration_s):
    """Return charge [C] and molar amounts [mol] for steady external current."""
    return _metal_stoichiometry(electrochemistry.faraday_stoichiometry(current_a, duration_s, 2))


def faraday_from_charge(charge_c):
    """Convert nonnegative external charge [C] into Daniell reaction amounts."""
    return _metal_stoichiometry(electrochemistry.faraday_from_charge(charge_c, 2))


def reaction_capacity(zn_metal_mol, cu_ion_mol):
    """Daniell-cell stoichiometric upper bound, not delivered charge."""
    result = electrochemistry.reaction_capacity(
        {"Zn": zn_metal_mol, "Cu2+": cu_ion_mol}, {"Zn": 1, "Cu2+": 1}, 2)
    return {"reaction_mol": result["reaction_mol"], "charge_c": result["charge_c"]}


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
