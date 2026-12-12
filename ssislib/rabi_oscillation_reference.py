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
    p_max = (omega0 * omega0) / (omega_gen * omega_gen)
    sin_half = math.sin(0.5 * omega_gen * t)
    p_excited = p_max * sin_half * sin_half

    return {
        "time_s": t,
        "generalized_omega_rad_s": omega_gen,
        "p_excited_max": p_max,
        "p_excited": p_excited,
        "p_ground": 1.0 - p_excited,
    }
