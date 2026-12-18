"""Midband common-emitter small-signal gain closed form (hybrid-π, no SPICE).

Assumptions (document, do not invent a transient solver):
- Quiescent collector current I_C sets g_m = I_C / V_T.
- Midband voltage gain Av ≈ -g_m (R_C ∥ R_L); Early resistance r_o neglected.
- Coupling capacitors shorted; bias network not loading the signal.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite

# Thermal voltage at ~300 K.
V_THERMAL_V = 0.026


def common_emitter_midband_gain(
    *,
    i_c_a: float = 1.0e-3,
    r_c_ohm: float = 4700.0,
    r_l_ohm: float = 4700.0,
    v_thermal_v: float = V_THERMAL_V,
) -> dict[str, float]:
    """Return g_m, AC load, and midband Av ≈ -g_m (R_C ∥ R_L)."""
    i_c = _finite(i_c_a, "i_c_a", positive=True)
    r_c = _finite(r_c_ohm, "r_c_ohm", positive=True)
    r_l = _finite(r_l_ohm, "r_l_ohm", positive=True)
    v_t = _finite(v_thermal_v, "v_thermal_v", positive=True)
    g_m = i_c / v_t
    r_ac = (r_c * r_l) / (r_c + r_l)
    a_v = -g_m * r_ac
    return {
        "g_m_s": g_m,
        "r_ac_ohm": r_ac,
        "a_v": a_v,
        "v_thermal_v": v_t,
    }
