"""Closed-form analytic response for an RLC series circuit (under/critically/overdamped)."""

import math

from ssislib.vacuum_validation import _finite


def rlc_natural_response(
    time_s: float,
    *,
    resistance_ohm: float = 4.0,
    inductance_h: float = 1.0,
    capacitance_f: float = 0.25,
    q0_c: float = 2.0,
    i0_a: float = 0.0,
    emf_v: float = 0.0,
) -> dict[str, float | str]:
    """Return exact charge, current, regime, and energies at time_s for an RLC series circuit."""
    t = _finite(time_s, "time_s", nonnegative=True)
    r = _finite(resistance_ohm, "resistance_ohm", nonnegative=True)
    l = _finite(inductance_h, "inductance_h", positive=True)
    c = _finite(capacitance_f, "capacitance_f", positive=True)
    q0 = _finite(q0_c, "q0_c")
    i0 = _finite(i0_a, "i0_a")
    emf = _finite(emf_v, "emf_v")

    q_eq = c * emf
    dq0 = q0 - q_eq
    alpha = r / (2.0 * l)
    omega0 = 1.0 / math.sqrt(l * c)
    disc = alpha * alpha - omega0 * omega0

    if disc < -1e-12:
        regime = "underdamped"
        omega_d = math.sqrt(-disc)
        a_coef = dq0
        b_coef = (i0 + alpha * dq0) / omega_d
        exp_t = math.exp(-alpha * t)
        cos_t = math.cos(omega_d * t)
        sin_t = math.sin(omega_d * t)
        dq = exp_t * (a_coef * cos_t + b_coef * sin_t)
        i = exp_t * (
            (-alpha * a_coef + omega_d * b_coef) * cos_t
            + (-alpha * b_coef - omega_d * a_coef) * sin_t
        )
    elif abs(disc) <= 1e-12:
        regime = "critically_damped"
        a_coef = dq0
        b_coef = i0 + alpha * dq0
        exp_t = math.exp(-alpha * t)
        dq = exp_t * (a_coef + b_coef * t)
        i = exp_t * (b_coef - alpha * (a_coef + b_coef * t))
    else:
        regime = "overdamped"
        s_diff = math.sqrt(disc)
        s1 = -alpha + s_diff
        s2 = -alpha - s_diff
        c1 = (i0 - s2 * dq0) / (s1 - s2)
        c2 = dq0 - c1
        e1 = math.exp(s1 * t)
        e2 = math.exp(s2 * t)
        dq = c1 * e1 + c2 * e2
        i = c1 * s1 * e1 + c2 * s2 * e2

    q = q_eq + dq
    cap_e = 0.5 * q * q / c
    ind_e = 0.5 * l * i * i
    e0 = 0.5 * q0 * q0 / c + 0.5 * l * i0 * i0
    emf_work = emf * (q - q0)
    dissipated_e = e0 + emf_work - cap_e - ind_e

    return {
        "time_s": t,
        "regime": regime,
        "charge_c": q,
        "current_a": i,
        "capacitor_energy_j": cap_e,
        "inductor_energy_j": ind_e,
        "emf_work_j": emf_work,
        "dissipated_energy_j": dissipated_e,
    }
