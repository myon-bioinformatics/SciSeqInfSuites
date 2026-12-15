"""Closed-form threshold, ISI, and firing rate reference for Leaky Integrate-and-Fire neurons."""

import math

from ssislib.vacuum_validation import _finite


def lif_firing_rate(
    *,
    c_m_f: float = 1.0e-9,
    g_l_s: float = 5.0e-8,
    v_rest_v: float = -0.07,
    v_reset_v: float = -0.07,
    v_th_v: float = -0.05,
    i_ext_a: float = 1.5e-9,
) -> dict[str, float]:
    """Return membrane time constant, threshold current, ISI, and firing rate in Hz."""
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
