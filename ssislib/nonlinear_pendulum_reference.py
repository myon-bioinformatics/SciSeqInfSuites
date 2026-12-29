"""Closed-form large-amplitude nonlinear pendulum period via AGM (elliptic integral K)."""

import math

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.math_primitives import complete_elliptic_k, versine
from ssislib.vacuum_validation import _finite


def pendulum_potential_energy(
    mass_kg: float,
    length_m: float,
    theta_rad: float,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return pendulum potential ``U = m g L (1 − cos θ)`` [J], zero at the bottom."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    theta = _finite(theta_rad, "theta_rad")
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    energy = mass * gravity * length * versine(theta)
    if not math.isfinite(energy):
        raise ValueError("pendulum_potential_energy must be a finite number")
    return float(energy)


def simple_pendulum_period(
    *,
    length_m: float = 1.0,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return the small-angle period ``2 π sqrt(L / g)`` [s]."""
    length = _finite(length_m, "length_m", positive=True)
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    return 2.0 * math.pi * math.sqrt(length / gravity)


def nonlinear_pendulum_period(
    *,
    length_m: float = 1.0,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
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
    energy = pendulum_potential_energy(mass, length, theta0, g)

    return {
        "small_angle_period_s": t0,
        "exact_period_s": period,
        "period_ratio": ratio,
        "initial_energy_j": energy,
    }
