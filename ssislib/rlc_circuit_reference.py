"""Closed-form analytic response for an RLC series circuit (under/critically/overdamped)."""

import math

from ssislib.faraday_induction_reference import inductor_stored_energy
from ssislib.math_primitives import damped_second_order_state
from ssislib.parallel_plate_capacitor_reference import capacitor_energy_from_charge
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
    dq, i, regime = damped_second_order_state(dq0, i0, alpha, omega0, t)

    q = q_eq + dq
    cap_e = capacitor_energy_from_charge(q, c)
    ind_e = inductor_stored_energy(l, i)
    e0 = capacitor_energy_from_charge(q0, c) + inductor_stored_energy(l, i0)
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
