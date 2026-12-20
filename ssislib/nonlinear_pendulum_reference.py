"""Closed-form large-amplitude nonlinear pendulum period via AGM (elliptic integral K)."""

import math

from ssislib.math_primitives import complete_elliptic_k, versine
from ssislib.vacuum_validation import _finite


def simple_pendulum_period(
    *,
    length_m: float = 1.0,
    gravity_mps2: float = 9.80665,
) -> float:
    """Return the small-angle period ``2 π sqrt(L / g)`` [s]."""
    length = _finite(length_m, "length_m", positive=True)
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    return 2.0 * math.pi * math.sqrt(length / gravity)


def nonlinear_pendulum_period(
    *,
    length_m: float = 1.0,
    gravity_mps2: float = 9.80665,
    theta0_rad: float = 1.2,
    mass_kg: float = 1.0,
) -> dict[str, float]:
    """Return exact period T(theta0) using Arithmetic-Geometric Mean and initial energy."""
    length = _finite(length_m, "length_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    theta0 = _finite(theta0_rad, "theta0_rad", positive=True)
    mass = _finite(mass_kg, "mass_kg", positive=True)
    if theta0 >= math.pi:
        raise ValueError("theta0_rad must be < pi")

    t0 = simple_pendulum_period(length_m=length, gravity_mps2=g)
    ratio = (2.0 / math.pi) * complete_elliptic_k(math.sin(0.5 * theta0))
    period = t0 * ratio
    energy = mass * g * length * versine(theta0)

    return {
        "small_angle_period_s": t0,
        "exact_period_s": period,
        "period_ratio": ratio,
        "initial_energy_j": energy,
    }
