"""Closed-form normal-mode reference for two mutually coupled symmetric LC circuits."""

import math

from ssislib.vacuum_validation import _finite


def mutual_inductance_lc_state(
    time_s: float,
    *,
    inductance_h: float = 1.0,
    mutual_m_h: float = 0.2,
    capacitance_f: float = 0.25,
    q1_0_c: float = 2.0,
    q2_0_c: float = 0.0,
) -> dict[str, float]:
    """Return exact charges, currents, normal-mode frequencies, and total energy."""
    t = _finite(time_s, "time_s", nonnegative=True)
    l = _finite(inductance_h, "inductance_h", positive=True)
    m = _finite(mutual_m_h, "mutual_m_h", nonnegative=True)
    if m >= l:
        raise ValueError("mutual_m_h must be < inductance_h")
    c = _finite(capacitance_f, "capacitance_f", positive=True)
    q1_0 = _finite(q1_0_c, "q1_0_c")
    q2_0 = _finite(q2_0_c, "q2_0_c")

    omega_plus = 1.0 / math.sqrt((l + m) * c)
    omega_minus = 1.0 / math.sqrt((l - m) * c)

    q_plus_0 = 0.5 * (q1_0 + q2_0)
    q_minus_0 = 0.5 * (q1_0 - q2_0)

    q_plus = q_plus_0 * math.cos(omega_plus * t)
    i_plus = -q_plus_0 * omega_plus * math.sin(omega_plus * t)

    q_minus = q_minus_0 * math.cos(omega_minus * t)
    i_minus = -q_minus_0 * omega_minus * math.sin(omega_minus * t)

    q1 = q_plus + q_minus
    q2 = q_plus - q_minus
    i1 = i_plus + i_minus
    i2 = i_plus - i_minus

    cap_e = 0.5 * (q1 * q1 + q2 * q2) / c
    mag_e = 0.5 * l * (i1 * i1 + i2 * i2) + m * i1 * i2

    return {
        "time_s": t,
        "omega_plus_rad_s": omega_plus,
        "omega_minus_rad_s": omega_minus,
        "q1_c": q1,
        "q2_c": q2,
        "i1_a": i1,
        "i2_a": i2,
        "total_energy_j": cap_e + mag_e,
    }
