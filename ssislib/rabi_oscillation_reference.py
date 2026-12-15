"""Closed-form two-level quantum Rabi oscillation reference (rotating-wave approximation)."""

import math

from ssislib.vacuum_validation import _finite


def rabi_population_state(
    time_s: float,
    *,
    rabi_omega_rad_s: float = 2.0,
    detuning_rad_s: float = 0.5,
) -> dict[str, float]:
    """Return generalized Rabi frequency, max excited probability, and Pe(t), Pg(t)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    omega0 = _finite(rabi_omega_rad_s, "rabi_omega_rad_s", positive=True)
    delta = _finite(detuning_rad_s, "detuning_rad_s")

    omega_gen = math.hypot(omega0, delta)
    r_omega = omega0 / omega_gen
    r_delta = delta / omega_gen
    p_max = r_omega * r_omega
    half_phase = 0.5 * omega_gen * t
    sin_half = math.sin(half_phase)
    cos_half = math.cos(half_phase)
    p_excited = p_max * sin_half * sin_half
    p_ground = r_delta * r_delta + p_max * cos_half * cos_half

    return {
        "time_s": t,
        "generalized_omega_rad_s": omega_gen,
        "p_excited_max": p_max,
        "p_excited": p_excited,
        "p_ground": p_ground,
    }
