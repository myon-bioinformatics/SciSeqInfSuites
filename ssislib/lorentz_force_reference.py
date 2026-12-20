"""Independent Lorentz-force closed-form reference (stdlib only).

SI units: coulomb (C), metre per second (m/s), volt per metre (V/m), tesla
(T), newton (N). Inputs are length-3 Cartesian vectors.

Charged-particle cyclotron drift stays in
``ssislib/charged_particle_em_reference.py``. The Lorentz velocity selector
stays in the exam catalog. This module evaluates the instantaneous force
``F = q (E + v × B)`` and does not integrate a trajectory.

Sign conventions
----------------
- Charge ``q`` is signed. A positive charge in a positive electric field
  along ``+x`` is pushed toward ``+x``.
- The magnetic term uses the right-hand cross product ``v × B``.
- Magnetic force is perpendicular to velocity, so ``F_magnetic · v = 0``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "lorentz_force",
    "lorentz_magnetic_force",
    "magnetic_force_dot_velocity",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _vector3(vector, name: str) -> tuple[float, float, float]:
    if type(vector) not in (list, tuple) or len(vector) != 3:
        raise ValueError(f"{name} must be a length-3 list or tuple")
    return (
        _finite(vector[0], f"{name}[0]"),
        _finite(vector[1], f"{name}[1]"),
        _finite(vector[2], f"{name}[2]"),
    )


def _finite_vector(components: tuple[float, float, float], name: str) -> tuple[float, float, float]:
    return (
        _finite_result(components[0], f"{name}[0]"),
        _finite_result(components[1], f"{name}[1]"),
        _finite_result(components[2], f"{name}[2]"),
    )


def _cross(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def lorentz_magnetic_force(
    charge_c: float,
    velocity_mps,
    b_field_t,
) -> tuple[float, float, float]:
    """Return the magnetic force ``F = q (v × B)`` [N]."""
    charge = _finite(charge_c, "charge_c")
    velocity = _vector3(velocity_mps, "velocity_mps")
    field = _vector3(b_field_t, "b_field_t")
    cross = _cross(velocity, field)
    return _finite_vector(
        (charge * cross[0], charge * cross[1], charge * cross[2]),
        "lorentz_magnetic_force",
    )


def lorentz_force(
    charge_c: float,
    velocity_mps,
    e_field_v_per_m,
    b_field_t,
) -> tuple[float, float, float]:
    """Return the Lorentz force ``F = q (E + v × B)`` [N]."""
    charge = _finite(charge_c, "charge_c")
    velocity = _vector3(velocity_mps, "velocity_mps")
    electric = _vector3(e_field_v_per_m, "e_field_v_per_m")
    magnetic = lorentz_magnetic_force(charge, velocity, b_field_t)
    return _finite_vector(
        (
            charge * electric[0] + magnetic[0],
            charge * electric[1] + magnetic[1],
            charge * electric[2] + magnetic[2],
        ),
        "lorentz_force",
    )


def magnetic_force_dot_velocity(
    charge_c: float,
    velocity_mps,
    b_field_t,
) -> float:
    """Return ``F_magnetic · v`` [W]. The magnetic force is perpendicular to ``v``."""
    force = lorentz_magnetic_force(charge_c, velocity_mps, b_field_t)
    velocity = _vector3(velocity_mps, "velocity_mps")
    power = force[0] * velocity[0] + force[1] * velocity[1] + force[2] * velocity[2]
    return _finite_result(power, "magnetic_force_dot_velocity")
