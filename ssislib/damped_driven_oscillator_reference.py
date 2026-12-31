"""Closed-form steady-state and resonance reference for a damped driven oscillator."""

import math

from ssislib.math_primitives import to_polar
from ssislib.vacuum_validation import _finite


def damped_driven_oscillator_steady(
    drive_omega_rad_s: float = 4.0,
    *,
    mass_kg: float = 1.0,
    damping_newtons_times_seconds_per_meter: float = 0.4,
    stiffness_newtons_per_meter: float = 16.0,
    drive_force_n: float = 2.0,
) -> dict[str, float]:
    """Return steady-state amplitude, phase lag, Q-factor, and peak resonance frequency."""
    wd = _finite(drive_omega_rad_s, "drive_omega_rad_s", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    c = _finite(damping_newtons_times_seconds_per_meter, "damping_newtons_times_seconds_per_meter", nonnegative=True)
    k = _finite(stiffness_newtons_per_meter, "stiffness_newtons_per_meter", positive=True)
    f0 = _finite(drive_force_n, "drive_force_n", nonnegative=True)

    omega0 = math.sqrt(k / m)
    denom_re = m * (omega0 - wd) * (omega0 + wd)
    denom_im = c * wd
    impedance, phase_lag = to_polar(denom_re, denom_im)
    if impedance == 0.0:
        raise ValueError("undamped exact resonance has unbounded steady-state amplitude")

    amplitude = f0 / impedance
    peak_sq = omega0 * omega0 - (c * c) / (2.0 * m * m)
    omega_peak = math.sqrt(max(peak_sq, 0.0))
    q_factor = math.sqrt(m * k) / c if c > 0.0 else math.inf

    return {
        "omega0_rad_s": omega0,
        "omega_peak_rad_s": omega_peak,
        "amplitude_m": amplitude,
        "phase_lag_rad": phase_lag,
        "q_factor": q_factor,
    }
