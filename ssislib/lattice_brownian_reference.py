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

A one-dimensional Brownian path that starts at ``x > 0`` and is absorbed
at the origin has the reflection closed forms

    P(survive past t) = erf(x / sqrt(4 D t))
    f(t) = x / sqrt(4 π D t^3) exp(-x^2 / (4 D t))

The free transition density and its reflection through the origin give
the absorbing density on the half-line. Exact binomial and multinomial
counts, the renewal probabilities, the Watson integral and the ballot
counts stay in Aoi. Ensemble walks, return counts and vote shuffles
stay in FluidFullSpeedSimulation. No animation.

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
from ssislib.simulation_inputs import validate_nonnegative_int, validate_positive_int
from ssislib.vacuum_validation import _finite

__all__ = (
    "absorbing_barrier_density",
    "barrier_hitting_probability",
    "barrier_survival_probability",
    "brownian_barrier_reference",
    "brownian_transition_density",
    "first_passage_density",
    "lattice_brownian_reference",
    "lattice_mean_squared_displacement",
    "local_return_asymptotic",
    "matched_diffusion_coefficient",
)


def lattice_mean_squared_displacement(
    steps: int,
    *,
    step_length_m: float = 1.0,
) -> float:
    """Return ``n a^2`` for a simple lattice walk of ``steps``."""
    count = validate_nonnegative_int(steps, "steps")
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
    axes = validate_positive_int(dimension, "dimension")
    return (length * length) / (2.0 * axes * duration)


def local_return_asymptotic(dimension: int, half_steps: int) -> float:
    """Return ``2 (d / (4 π n))^(d/2)`` for the origin probability after ``2n`` steps."""
    axes = validate_positive_int(dimension, "dimension")
    half = validate_positive_int(half_steps, "half_steps")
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
    count = validate_nonnegative_int(steps, "steps")
    length = _finite(step_length_m, "step_length_m", positive=True)
    duration = _finite(step_time_s, "step_time_s", positive=True)
    axes = validate_positive_int(dimension, "dimension")
    half = validate_nonnegative_int(half_steps, "half_steps")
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


def _diffusivity(value: float) -> float:
    return _finite(value, "diffusivity_m2_s", positive=True)


def brownian_transition_density(
    time_s: float,
    displacement_m: float,
    *,
    diffusivity_m2_s: float = 0.5,
) -> float:
    """Return the free 1D Brownian density at ``displacement_m`` after ``time_s``."""
    time = _finite(time_s, "time_s", positive=True)
    displacement = _finite(displacement_m, "displacement_m")
    diffusion = _diffusivity(diffusivity_m2_s)
    scale = 4.0 * diffusion * time
    return math.exp(-(displacement * displacement) / scale) / math.sqrt(math.pi * scale)


def absorbing_barrier_density(
    time_s: float,
    position_m: float,
    *,
    start_m: float = 1.0,
    diffusivity_m2_s: float = 0.5,
) -> float:
    """Return the absorbing-barrier density by reflecting the free density at 0."""
    position = _finite(position_m, "position_m", positive=True)
    start = _finite(start_m, "start_m", positive=True)
    direct = brownian_transition_density(
        time_s,
        position - start,
        diffusivity_m2_s=diffusivity_m2_s,
    )
    # The two densities coalesce near the absorbing wall; expm1 preserves
    # their small positive difference instead of subtracting rounded equals.
    time = _finite(time_s, "time_s", positive=True)
    diffusion = _diffusivity(diffusivity_m2_s)
    scale = 4.0 * diffusion * time
    return direct * -math.expm1(-(4.0 * position * start) / scale)


def _barrier_scaled_start(time_s, start_m, diffusivity_m2_s):
    time = _finite(time_s, "time_s", nonnegative=True)
    start = _finite(start_m, "start_m", positive=True)
    diffusion = _diffusivity(diffusivity_m2_s)
    return math.inf if time == 0.0 else start / math.sqrt(4.0 * diffusion * time)


def barrier_survival_probability(
    time_s: float,
    *,
    start_m: float = 1.0,
    diffusivity_m2_s: float = 0.5,
) -> float:
    """Return ``erf(start / sqrt(4 D t))``, the chance of staying above 0."""
    return math.erf(_barrier_scaled_start(time_s, start_m, diffusivity_m2_s))


def barrier_hitting_probability(
    time_s: float,
    *,
    start_m: float = 1.0,
    diffusivity_m2_s: float = 0.5,
) -> float:
    """Return the chance of hitting the origin by ``time_s``."""
    # erfc avoids rounding the rare hitting probability to zero when erf rounds to one.
    return math.erfc(_barrier_scaled_start(time_s, start_m, diffusivity_m2_s))


def first_passage_density(
    time_s: float,
    *,
    start_m: float = 1.0,
    diffusivity_m2_s: float = 0.5,
) -> float:
    """Return the first-passage density at the origin."""
    time = _finite(time_s, "time_s", positive=True)
    start = _finite(start_m, "start_m", positive=True)
    diffusion = _diffusivity(diffusivity_m2_s)
    return (
        start
        / math.sqrt(4.0 * math.pi * diffusion * time ** 3)
        * math.exp(-(start * start) / (4.0 * diffusion * time))
    )


def brownian_barrier_reference(
    time_s: float = 1.0,
    *,
    start_m: float = 1.0,
    position_m: float = 1.0,
    diffusivity_m2_s: float = 0.5,
) -> dict[str, float]:
    """Return the free density, the absorbing density, survival and first passage."""
    survival = barrier_survival_probability(
        time_s,
        start_m=start_m,
        diffusivity_m2_s=diffusivity_m2_s,
    )
    hitting = barrier_hitting_probability(
        time_s,
        start_m=start_m,
        diffusivity_m2_s=diffusivity_m2_s,
    )
    return {
        "time_s": _finite(time_s, "time_s", positive=True),
        "start_m": _finite(start_m, "start_m", positive=True),
        "position_m": _finite(position_m, "position_m", positive=True),
        "diffusivity_m2_s": _diffusivity(diffusivity_m2_s),
        "free_density_per_m": brownian_transition_density(
            time_s,
            position_m - start_m,
            diffusivity_m2_s=diffusivity_m2_s,
        ),
        "absorbing_density_per_m": absorbing_barrier_density(
            time_s,
            position_m,
            start_m=start_m,
            diffusivity_m2_s=diffusivity_m2_s,
        ),
        "survival_probability": survival,
        "hitting_probability": hitting,
        "first_passage_density_per_s": first_passage_density(
            time_s,
            start_m=start_m,
            diffusivity_m2_s=diffusivity_m2_s,
        ),
        "probability_gap": survival + hitting - 1.0,
    }
