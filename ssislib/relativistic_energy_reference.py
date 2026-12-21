"""Independent special-relativistic energy closed-form reference (stdlib only).

SI units: kilogram (kg), metre per second (m/s), kilogram metre per second
(kg m/s), joule (J). The speed of light is reused from
``exam_science_common.C_LIGHT``. Rest energy ``m c²`` is reused from
``nuclear_binding_reference.mass_energy``.

Sign conventions
----------------
- Speed magnitude is strictly below ``c``. Beta satisfies ``|β| < 1``.
- Momentum is signed. Mass is positive.
- Lorentz factor ``γ = 1 / sqrt(1 − β²) = hypot(1, p / (m c))``.
- Total energy ``E = γ m c² = hypot(m c², p c)``.
- Kinetic energy ``K = (γ − 1) m c² = E − m c²``.
- The speed form uses ``K = m v² γ² / (γ + 1)``. The momentum form uses
  ``K = (p c)² / (E + m c²)``. Both stay nonzero for a small finite speed
  or momentum, where subtracting the rest energy cancels.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import C_LIGHT
from ssislib.nuclear_binding_reference import mass_energy
from ssislib.vacuum_validation import _finite

__all__ = (
    "lorentz_gamma_from_beta",
    "lorentz_gamma_from_momentum",
    "lorentz_gamma_from_speed",
    "relativistic_kinetic_energy_from_momentum",
    "relativistic_kinetic_energy_from_speed",
    "relativistic_total_energy_from_momentum",
    "relativistic_total_energy_from_speed",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def lorentz_gamma_from_beta(beta: float) -> float:
    """Return the Lorentz factor ``γ = 1 / sqrt(1 − β²)``."""
    value = _finite(beta, "beta")
    if abs(value) >= 1.0:
        raise ValueError("beta must satisfy |beta| < 1")
    return _finite_result(1.0 / math.sqrt(1.0 - value * value), "lorentz_gamma_from_beta")


def lorentz_gamma_from_speed(speed_mps: float) -> float:
    """Return the Lorentz factor from a speed whose magnitude is below ``c``."""
    speed = _finite(speed_mps, "speed_mps")
    if abs(speed) >= C_LIGHT:
        raise ValueError("speed_mps magnitude must be < speed of light")
    return lorentz_gamma_from_beta(speed / C_LIGHT)


def lorentz_gamma_from_momentum(momentum_kg_mps: float, mass_kg: float) -> float:
    """Return ``γ = hypot(1, p / (m c))``."""
    momentum = _finite(momentum_kg_mps, "momentum_kg_mps")
    mass = _finite(mass_kg, "mass_kg", positive=True)
    return _finite_result(
        math.hypot(1.0, momentum / (mass * C_LIGHT)),
        "lorentz_gamma_from_momentum",
    )


def relativistic_total_energy_from_speed(mass_kg: float, speed_mps: float) -> float:
    """Return total energy ``E = γ m c²`` [J] from speed."""
    energy = lorentz_gamma_from_speed(speed_mps) * mass_energy(mass_kg)
    return _finite_result(energy, "relativistic_total_energy_from_speed")


def relativistic_kinetic_energy_from_speed(mass_kg: float, speed_mps: float) -> float:
    """Return kinetic energy ``K = m v² γ² / (γ + 1)`` [J] from speed."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    speed = _finite(speed_mps, "speed_mps")
    gamma = lorentz_gamma_from_speed(speed)
    energy = mass * speed * speed * gamma * gamma / (gamma + 1.0)
    return _finite_result(energy, "relativistic_kinetic_energy_from_speed")


def relativistic_total_energy_from_momentum(
    momentum_kg_mps: float,
    mass_kg: float,
) -> float:
    """Return total energy ``E = hypot(m c², p c)`` [J] from momentum."""
    rest = mass_energy(mass_kg)
    momentum = _finite(momentum_kg_mps, "momentum_kg_mps")
    return _finite_result(
        math.hypot(rest, momentum * C_LIGHT),
        "relativistic_total_energy_from_momentum",
    )


def relativistic_kinetic_energy_from_momentum(
    momentum_kg_mps: float,
    mass_kg: float,
) -> float:
    """Return kinetic energy ``K = (p c)² / (E + m c²)`` [J] from momentum."""
    rest = mass_energy(mass_kg)
    momentum = _finite(momentum_kg_mps, "momentum_kg_mps")
    total = relativistic_total_energy_from_momentum(momentum, mass_kg)
    energy = (momentum * C_LIGHT) ** 2 / (total + rest)
    return _finite_result(energy, "relativistic_kinetic_energy_from_momentum")
