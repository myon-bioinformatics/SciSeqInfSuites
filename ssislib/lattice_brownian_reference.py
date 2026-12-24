"""Lattice random walk and Brownian closed forms (stdlib only).

A simple walk on Z^d takes steps of length ``a``. After ``n`` steps the
mean squared distance from the origin is ``n a^2``, in every dimension.
Matching that walk to continuum diffusion fixes the coefficient

    D = a^2 / (2 d Δt)

so that ``2 d D t`` with ``t = n Δt`` equals the lattice mean square.
The Stokes–Einstein coefficient and the continuum mean square
``2 d D t`` stay in ``einstein_smoluchowski_diffusion``; this module
calls that function and does not recompute the drag.

The probability of being back at the origin after ``2n`` steps tends to

    2 (d / (4 π n))^(d/2)

Exact binomial and multinomial counts, the renewal probabilities and
the Watson integral stay in Aoi. Ensemble walks and return counts stay
in FluidFullSpeedSimulation. No animation.

Sign conventions
----------------
- ``steps`` and ``half_steps`` are nonnegative integers.
- ``step_length_m > 0`` and ``step_time_s > 0``.
- ``dimension`` is a positive integer. The local asymptotic is stated
  for the simple walk and is evaluated for any positive dimension.
"""

from __future__ import annotations

import math

from ssislib.exam_science_wave_induced_loop_jeans import einstein_smoluchowski_diffusion
from ssislib.vacuum_validation import _finite

__all__ = (
    "lattice_brownian_reference",
    "lattice_mean_squared_displacement",
    "local_return_asymptotic",
    "matched_diffusion_coefficient",
)


def _nonnegative_int(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def lattice_mean_squared_displacement(
    steps: int,
    *,
    step_length_m: float = 1.0,
) -> float:
    """Return ``n a^2`` for a simple lattice walk of ``steps``."""
    count = _nonnegative_int(steps, "steps")
    length = _finite(step_length_m, "step_length_m", positive=True)
    return count * length * length


def matched_diffusion_coefficient(
    *,
    step_length_m: float = 1.0,
    step_time_s: float = 1.0,
    dimension: int = 2,
) -> float:
    """Return ``a^2 / (2 d Δt)``, the diffusion coefficient of the matched walk."""
    length = _finite(step_length_m, "step_length_m", positive=True)
    duration = _finite(step_time_s, "step_time_s", positive=True)
    axes = _positive_int(dimension, "dimension")
    return (length * length) / (2.0 * axes * duration)


def local_return_asymptotic(dimension: int, half_steps: int) -> float:
    """Return ``2 (d / (4 π n))^(d/2)`` for the origin probability after ``2n`` steps."""
    axes = _positive_int(dimension, "dimension")
    half = _nonnegative_int(half_steps, "half_steps")
    if half == 0:
        raise ValueError("half_steps must be a positive integer")
    return 2.0 * (axes / (4.0 * math.pi * half)) ** (axes / 2.0)


def lattice_brownian_reference(
    steps: int = 20,
    *,
    step_length_m: float = 1.0,
    step_time_s: float = 1.0,
    dimension: int = 2,
    half_steps: int = 40,
) -> dict[str, float]:
    """Return the lattice mean square, the matched continuum mean square, and the local return asymptotic.

    The continuum value uses ``D = a^2 / (2 d Δt)`` and ``t = n Δt``, so it
    equals the lattice mean square. Stokes–Einstein inputs are accepted only
    through ``einstein_smoluchowski_diffusion`` when a caller asks for that
    coefficient separately; the defaults here are the unit lattice walk.
    """
    count = _nonnegative_int(steps, "steps")
    length = _finite(step_length_m, "step_length_m", positive=True)
    duration = _finite(step_time_s, "step_time_s", positive=True)
    axes = _positive_int(dimension, "dimension")
    half = _nonnegative_int(half_steps, "half_steps")
    lattice = lattice_mean_squared_displacement(count, step_length_m=length)
    diffusion = matched_diffusion_coefficient(
        step_length_m=length,
        step_time_s=duration,
        dimension=axes,
    )
    time_s = count * duration
    continuum = 2.0 * axes * diffusion * time_s
    return {
        "steps": float(count),
        "dimension": float(axes),
        "lattice_msd_m2": lattice,
        "diffusion_coeff_m2_s": diffusion,
        "continuum_msd_m2": continuum,
        "msd_gap_m2": continuum - lattice,
        "local_return_asymptotic": local_return_asymptotic(axes, half) if half else 0.0,
        "stokes_msd_m2": einstein_smoluchowski_diffusion(
            time_s,
            dimension=axes,
        )["msd_m2"],
    }
