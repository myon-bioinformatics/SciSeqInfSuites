"""Closed-form Wheatstone bridge balance, open-circuit voltage, and Thevenin model.

Assumes four positive resistances in the classic diamond, DC supply between
A–C, and sense nodes B (R1–R2 divider) and D (R3–R4 divider). No SPICE.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite


def wheatstone_bridge_state(
    *,
    r1_ohm: float = 100.0,
    r2_ohm: float = 200.0,
    r3_ohm: float = 150.0,
    r4_ohm: float = 300.0,
    v_supply_v: float = 10.0,
) -> dict[str, float]:
    """Return bridge node voltages, open-circuit V_BD, balance flag, and R_th.

    Balance when R1/R2 = R3/R4 (equivalently R1·R4 = R2·R3). Unbalanced
    open-circuit sense voltage is the difference of the two divider taps.
    Thevenin resistance seen by a load between B and D (supply shorted):
        R_th = (R1∥R2) + (R3∥R4).
    """
    r1 = _finite(r1_ohm, "r1_ohm", positive=True)
    r2 = _finite(r2_ohm, "r2_ohm", positive=True)
    r3 = _finite(r3_ohm, "r3_ohm", positive=True)
    r4 = _finite(r4_ohm, "r4_ohm", positive=True)
    v = _finite(v_supply_v, "v_supply_v")

    v_b = v * r2 / (r1 + r2)
    v_d = v * r4 / (r3 + r4)
    v_bridge = v_b - v_d
    product_scale = max(abs(r1 * r4), abs(r2 * r3), 1.0)
    balanced = 1.0 if abs(r1 * r4 - r2 * r3) < 1e-12 * product_scale else 0.0
    r_th = (r1 * r2) / (r1 + r2) + (r3 * r4) / (r3 + r4)

    return {
        "v_b_v": v_b,
        "v_d_v": v_d,
        "v_bridge_v": v_bridge,
        "is_balanced": balanced,
        "r_thevenin_ohm": r_th,
        "v_thevenin_v": v_bridge,
    }


def wheatstone_loaded_voltage(
    *,
    r1_ohm: float = 100.0,
    r2_ohm: float = 200.0,
    r3_ohm: float = 150.0,
    r4_ohm: float = 300.0,
    v_supply_v: float = 10.0,
    r_load_ohm: float = 1000.0,
) -> dict[str, float]:
    """Return sense voltage with finite load R_L across B–D via Thevenin divider."""
    r_load = _finite(r_load_ohm, "r_load_ohm", positive=True)
    open_state = wheatstone_bridge_state(
        r1_ohm=r1_ohm,
        r2_ohm=r2_ohm,
        r3_ohm=r3_ohm,
        r4_ohm=r4_ohm,
        v_supply_v=v_supply_v,
    )
    v_th = open_state["v_thevenin_v"]
    r_th = open_state["r_thevenin_ohm"]
    v_load = v_th * r_load / (r_th + r_load)
    return {
        **open_state,
        "r_load_ohm": r_load,
        "v_load_v": v_load,
    }
