"""Closed-form analytic reference for Landau-Lifshitz-Gilbert damped spin precession."""

import math

from ssislib.math_primitives import from_polar
from ssislib.vacuum_validation import _finite


def spin_precession_state(
    time_s: float,
    *,
    gyro_ratio: float = 1.0,
    bz_tesla: float = 2.0,
    damping_alpha: float = 0.1,
    theta0_rad: float = 1.0,
) -> dict[str, float]:
    """Return exact unit-spin components (mx, my, mz) and Larmor frequency at time_s."""
    t = _finite(time_s, "time_s", nonnegative=True)
    gamma = _finite(gyro_ratio, "gyro_ratio", positive=True)
    bz = _finite(bz_tesla, "bz_tesla", positive=True)
    alpha = _finite(damping_alpha, "damping_alpha", nonnegative=True)
    theta0 = _finite(theta0_rad, "theta0_rad", positive=True)
    if theta0 >= math.pi:
        raise ValueError("theta0_rad must be in (0, pi)")

    omega_l = gamma * bz
    mz0 = math.cos(theta0)
    eta = math.atanh(mz0) + alpha * omega_l * t
    mz = math.tanh(eta)
    r_perp = 1.0 / math.cosh(eta)
    phi = omega_l * t
    mx, my = from_polar(r_perp, phi)

    return {
        "time_s": t,
        "omega_larmor_rad_s": omega_l,
        "mx": mx,
        "my": my,
        "mz": mz,
        "zeeman_energy": -mz * bz,
    }
