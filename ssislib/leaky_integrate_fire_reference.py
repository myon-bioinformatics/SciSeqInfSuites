"""Closed-form LIF membrane trajectory, spike time, and firing-rate references.

Between spikes the linear ODE
    τ_m dV/dt = -(V - V_r) + R I
has the exact solution
    V(t) = V_∞ + (V0 - V_∞) e^{-t/τ_m},  V_∞ = V_r + R I
(SI volts, amperes, ohms, seconds). Spiking is a threshold crossing at V_th
with instantaneous reset to V_reset; no looped numeric simulator is required.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

# Default biological-scale membrane parameters (SI).
DEFAULT_V_REST_V = -70.0e-3
DEFAULT_V_RESET_V = -70.0e-3
DEFAULT_V_TH_V = -55.0e-3
DEFAULT_TAU_M_S = 20.0e-3
DEFAULT_R_OHM = 20.0e6


def membrane_asymptote_v(
    *,
    v_rest_v: float = DEFAULT_V_REST_V,
    membrane_resistance_ohm: float = DEFAULT_R_OHM,
    i_ext_a: float = 0.0,
) -> float:
    """Return V_∞ = V_r + R I [V] for constant injected current."""
    v_r = _finite(v_rest_v, "v_rest_v")
    r = _finite(membrane_resistance_ohm, "membrane_resistance_ohm", positive=True)
    i_ext = _finite(i_ext_a, "i_ext_a")
    return v_r + r * i_ext


def membrane_voltage_v(
    time_s: float,
    *,
    v0_v: float = DEFAULT_V_RESET_V,
    v_rest_v: float = DEFAULT_V_REST_V,
    tau_m_s: float = DEFAULT_TAU_M_S,
    membrane_resistance_ohm: float = DEFAULT_R_OHM,
    i_ext_a: float = 0.0,
) -> float:
    """Return exact subthreshold V(t) on one inter-spike interval [V].

    Valid for t >= 0 after a reset (or arbitrary initial V0) while V stays
    below threshold; does not apply an automatic reset itself.
    """
    t = _finite(time_s, "time_s", nonnegative=True)
    v0 = _finite(v0_v, "v0_v")
    tau = _finite(tau_m_s, "tau_m_s", positive=True)
    v_inf = membrane_asymptote_v(
        v_rest_v=v_rest_v,
        membrane_resistance_ohm=membrane_resistance_ohm,
        i_ext_a=i_ext_a,
    )
    return v_inf + (v0 - v_inf) * math.exp(-t / tau)


def next_spike_time_s(
    *,
    v0_v: float = DEFAULT_V_RESET_V,
    v_rest_v: float = DEFAULT_V_REST_V,
    v_th_v: float = DEFAULT_V_TH_V,
    tau_m_s: float = DEFAULT_TAU_M_S,
    membrane_resistance_ohm: float = DEFAULT_R_OHM,
    i_ext_a: float = 1.0e-9,
) -> float:
    """Return analytic first threshold-crossing time [s] for constant I.

    Returns +inf when V_∞ <= V_th (no spike). Requires V0 < V_th.
    """
    v0 = _finite(v0_v, "v0_v")
    v_th = _finite(v_th_v, "v_th_v")
    tau = _finite(tau_m_s, "tau_m_s", positive=True)
    if v0 >= v_th:
        raise ValueError("v0_v must be < v_th_v")
    v_inf = membrane_asymptote_v(
        v_rest_v=v_rest_v,
        membrane_resistance_ohm=membrane_resistance_ohm,
        i_ext_a=i_ext_a,
    )
    if v_inf <= v_th:
        return math.inf
    # V_th = V_∞ + (V0 - V_∞) e^{-t/τ}  →  t = τ ln((V0 - V_∞)/(V_th - V_∞))
    return tau * math.log((v0 - v_inf) / (v_th - v_inf))


def lif_firing_rate(
    *,
    c_m_f: float = 1.0e-9,
    g_l_s: float = 5.0e-8,
    v_rest_v: float = -0.07,
    v_reset_v: float = -0.07,
    v_th_v: float = -0.05,
    i_ext_a: float = 1.5e-9,
) -> dict[str, float]:
    """Return membrane time constant, threshold current, ISI, and firing rate in Hz.

    Conductance form of the same LIF ODE: τ = C_m/g_L, R = 1/g_L.
    """
    c_m = _finite(c_m_f, "c_m_f", positive=True)
    g_l = _finite(g_l_s, "g_l_s", positive=True)
    v_rest = _finite(v_rest_v, "v_rest_v")
    v_reset = _finite(v_reset_v, "v_reset_v")
    v_th = _finite(v_th_v, "v_th_v")
    if v_th <= v_reset:
        raise ValueError("v_th_v must be > v_reset_v")
    i_ext = _finite(i_ext_a, "i_ext_a")

    tau_m = c_m / g_l
    i_th = g_l * (v_th - v_rest)
    v_inf = v_rest + i_ext / g_l

    if v_inf <= v_th:
        isi = math.inf
        rate = 0.0
    else:
        isi = tau_m * math.log1p((v_th - v_reset) / (v_inf - v_th))
        rate = 1.0 / isi

    return {
        "tau_m_s": tau_m,
        "i_threshold_a": i_th,
        "v_inf_v": v_inf,
        "isi_s": isi,
        "firing_rate_hz": rate,
    }
