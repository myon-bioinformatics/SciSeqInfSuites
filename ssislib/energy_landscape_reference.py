"""Independent energy-landscape closed-form reference (stdlib only).

SI units: metre (m), joule (J), reciprocal metre (1/m). Classical spring
energy stays in ``hooke_law_reference``. Canonical Boltzmann weights on a
landscape stay in ``canonical_ensemble_reference``.

The molecular Lennard-Jones force field in ``vacuum_model`` uses kJ/mol and
nanometres. This module is the SI pair and well potentials in joules and
metres, including the analytic minima used as landscape checks.

Sign conventions
----------------
- Lennard-Jones ``V = 4 ε [(σ/r)^12 − (σ/r)^6]``. The well minimum is
  ``r = 2^(1/6) σ`` and ``V = −ε``.
- Morse ``V = D_e (1 − exp(−a (r − r_e)))^2 − D_e``. The minimum is
  ``V = −D_e`` at ``r = r_e``, and ``V → 0`` as ``r → ∞``.
- Double well ``V = λ (x² − a²)²``. Minima ``V = 0`` at ``x = ±a``. The
  barrier at ``x = 0`` has height ``λ a^4``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "double_well_barrier_j",
    "double_well_potential",
    "lennard_jones_minimum_separation",
    "lennard_jones_potential",
    "morse_potential",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def lennard_jones_potential(
    separation_m: float,
    epsilon_j: float,
    sigma_m: float,
) -> float:
    """Return Lennard-Jones pair energy ``4 ε [(σ/r)^12 − (σ/r)^6]`` [J]."""
    separation = _finite(separation_m, "separation_m", positive=True)
    epsilon = _finite(epsilon_j, "epsilon_j", positive=True)
    sigma = _finite(sigma_m, "sigma_m", positive=True)
    ratio = sigma / separation
    ratio6 = ratio ** 6
    potential = 4.0 * epsilon * (ratio6 * ratio6 - ratio6)
    return _finite_result(potential, "lennard_jones_potential")


def lennard_jones_minimum_separation(sigma_m: float) -> float:
    """Return the Lennard-Jones minimum separation ``2^(1/6) σ`` [m]."""
    sigma = _finite(sigma_m, "sigma_m", positive=True)
    return _finite_result(sigma * (2.0 ** (1.0 / 6.0)), "lennard_jones_minimum_separation")


def morse_potential(
    separation_m: float,
    well_depth_j: float,
    width_per_m: float,
    equilibrium_m: float,
) -> float:
    """Return Morse energy ``D_e (1 − exp(−a (r − r_e)))^2 − D_e`` [J]."""
    separation = _finite(separation_m, "separation_m", positive=True)
    depth = _finite(well_depth_j, "well_depth_j", positive=True)
    width = _finite(width_per_m, "width_per_m", positive=True)
    equilibrium = _finite(equilibrium_m, "equilibrium_m", positive=True)
    displacement = math.exp(-width * (separation - equilibrium))
    potential = depth * (1.0 - displacement) ** 2 - depth
    return _finite_result(potential, "morse_potential")


def double_well_potential(
    coordinate_m: float,
    quartic_j_per_m4: float,
    well_offset_m: float,
) -> float:
    """Return double-well energy ``λ (x² − a²)²`` [J]."""
    coordinate = _finite(coordinate_m, "coordinate_m")
    quartic = _finite(quartic_j_per_m4, "quartic_j_per_m4", positive=True)
    offset = _finite(well_offset_m, "well_offset_m", positive=True)
    potential = quartic * (coordinate * coordinate - offset * offset) ** 2
    return _finite_result(potential, "double_well_potential")


def double_well_barrier_j(quartic_j_per_m4: float, well_offset_m: float) -> float:
    """Return the double-well barrier height ``λ a^4`` [J]."""
    return double_well_potential(0.0, quartic_j_per_m4, well_offset_m)
