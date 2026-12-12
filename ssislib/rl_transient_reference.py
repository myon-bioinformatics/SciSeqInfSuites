"""Closed-form analytic transient reference for an RL series circuit."""

import math

from ssislib.vacuum_validation import _finite


def rl_transient_state(
    time_s: float,
    *,
    resistance_ohm: float = 10.0,
    inductance_h: float = 0.5,
    emf_v: float = 12.0,
    i0_a: float = 0.0,
) -> dict[str, float]:
    """Return time constant, current, inductor energy, EMF work, and Joule heat at time_s."""
    t = _finite(time_s, "time_s", nonnegative=True)
    r = _finite(resistance_ohm, "resistance_ohm", positive=True)
    l = _finite(inductance_h, "inductance_h", positive=True)
    emf = _finite(emf_v, "emf_v")
    i0 = _finite(i0_a, "i0_a")

    tau = l / r
    i_steady = emf / r
    exp_t = math.exp(-t / tau)
    one_minus_exp = -math.expm1(-t / tau)

    current = i_steady + (i0 - i_steady) * exp_t
    ind_e = 0.5 * l * current * current
    ind_e0 = 0.5 * l * i0 * i0
    charge = i_steady * t + tau * (i0 - i_steady) * one_minus_exp
    emf_work = emf * charge
    joule_heat = ind_e0 + emf_work - ind_e

    return {
        "time_s": t,
        "tau_s": tau,
        "i_steady_a": i_steady,
        "current_a": current,
        "inductor_energy_j": ind_e,
        "emf_work_j": emf_work,
        "joule_heat_j": joule_heat,
    }
