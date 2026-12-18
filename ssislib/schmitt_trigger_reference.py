"""Closed-form Schmitt-trigger thresholds from resistive positive feedback.

Inverting comparator with feedback: non-inverting input is a divider between
the input node (through R1) and the saturated output (through R2). With
symmetric rails ±V_sat and grounded reference on the inverting input,
thresholds are
    V_th± = ± V_sat · R1 / (R1 + R2)
(hysteresis width 2 β V_sat with β = R1/(R1+R2)). No dynamic SPICE model.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite


def schmitt_inverting_thresholds(
    *,
    r1_ohm: float = 1000.0,
    r2_ohm: float = 10000.0,
    v_sat_v: float = 15.0,
) -> dict[str, float]:
    """Return ± thresholds, hysteresis, and feedback fraction β for inverting Schmitt."""
    r1 = _finite(r1_ohm, "r1_ohm", positive=True)
    r2 = _finite(r2_ohm, "r2_ohm", positive=True)
    v_sat = _finite(v_sat_v, "v_sat_v", positive=True)
    beta = r1 / (r1 + r2)
    v_th_high = beta * v_sat
    v_th_low = -beta * v_sat
    return {
        "beta": beta,
        "v_th_high_v": v_th_high,
        "v_th_low_v": v_th_low,
        "hysteresis_v": v_th_high - v_th_low,
        "v_sat_v": v_sat,
    }


def schmitt_noninverting_thresholds(
    *,
    r1_ohm: float = 1000.0,
    r2_ohm: float = 10000.0,
    v_sat_v: float = 15.0,
    v_ref_v: float = 0.0,
) -> dict[str, float]:
    """Return thresholds for non-inverting Schmitt with divider to V_ref.

    Feedback fraction α = R2/(R1+R2) from output to + input; R1 to V_ref.
    Thresholds: V_th = α V_out + (1-α) V_ref evaluated at V_out = ±V_sat.
    """
    r1 = _finite(r1_ohm, "r1_ohm", positive=True)
    r2 = _finite(r2_ohm, "r2_ohm", positive=True)
    v_sat = _finite(v_sat_v, "v_sat_v", positive=True)
    v_ref = _finite(v_ref_v, "v_ref_v")
    alpha = r2 / (r1 + r2)
    v_th_high = alpha * v_sat + (1.0 - alpha) * v_ref
    v_th_low = alpha * (-v_sat) + (1.0 - alpha) * v_ref
    return {
        "alpha": alpha,
        "v_th_high_v": v_th_high,
        "v_th_low_v": v_th_low,
        "hysteresis_v": v_th_high - v_th_low,
        "v_ref_v": v_ref,
        "v_sat_v": v_sat,
    }
