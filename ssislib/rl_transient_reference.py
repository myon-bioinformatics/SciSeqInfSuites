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
    x = t / tau
    exp_t = math.exp(-x)
    rise = -math.expm1(-x)
    if x < 0.01:
        # Integrals of (1 - exp(-u)) and its square from 0 to x.
        ramp = x**2 * (0.5 + x * (-1 / 6 + x * (1 / 24 + x * (-1 / 120 + x/720))))
        ramp_sq = x**3 * (1 / 3 + x * (-1 / 4 + x * (7 / 60 + x * (-1 / 24 + x * 31 / 2520))))
    else:
        ramp = x - rise
        ramp_sq = ramp - rise**2 / 2

    # i(u) = i0 * exp(-u) + i_steady * (1 - exp(-u)).
    # Integrate R*i(u)^2 directly instead of subtracting close energies.
    current = i0 * exp_t + i_steady * rise
    ind_e = 0.5 * l * current * current
    if math.isfinite(x):
        ramp_time, ramp_sq_time = tau * ramp, tau * ramp_sq
    else:
        ramp_time, ramp_sq_time = t - tau, t - 1.5 * tau
    emf_work = emf * (i0 * tau * rise + i_steady * ramp_time)
    joule_heat = r * (
        i0**2 * tau * rise * (1 + exp_t) / 2
        + i0 * i_steady * tau * rise**2
        + i_steady**2 * ramp_sq_time
    )

    return {
        "time_s": t,
        "tau_s": tau,
        "i_steady_a": i_steady,
        "current_a": current,
        "inductor_energy_j": ind_e,
        "emf_work_j": emf_work,
        "joule_heat_j": joule_heat,
    }
