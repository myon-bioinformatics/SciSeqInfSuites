"""Independent SI point-charge electrostatic closed-form reference (stdlib only).

SI units throughout: coulomb (C), metre (m), newton (N), volt per metre (V/m),
volt (V), joule (J). Vacuum permittivity ε₀ is reused from ``maxwell_vacuum_reference``.
The Coulomb constant is ``k = 1 / (4 π ε₀)``.

This is SI electrostatics. It is not the molecular Coulomb force field in
``ssislib.vacuum_model``, which uses kJ/mol and nm. The uniform-sphere Gauss
field already lives in ``gauss_charged_sphere`` and is not reimplemented here.

Sign conventions
----------------
- Scalar force ``F = k q1 q2 / r²``: positive means repulsion, negative means
  attraction.
- 3D force on charge 1 due to charge 2 is along the vector from charge 2 to
  charge 1. Like signs therefore push charge 1 away from charge 2.
- Radial electric field ``E = k q / r²``: positive is outward from a positive
  source charge.
- Potential ``V = k q / r`` with ``V → 0`` as ``r → ∞``.
- Pair energy ``U = k q1 q2 / r`` is signed: like charges store positive
  energy, opposite charges store negative energy. Zero at infinite separation.
- A charge in a potential has energy ``U = q V``.
"""

from __future__ import annotations

import math

from ssislib.maxwell_vacuum_reference import EPSILON_0
from ssislib.vacuum_validation import _finite

__all__ = (
    "charge_potential_energy",
    "coulomb_constant",
    "coulomb_force",
    "coulomb_force_vector",
    "electrostatic_pair_energy",
    "point_charge_electric_field",
    "point_charge_potential",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _position3(position, name: str) -> tuple[float, float, float]:
    if type(position) not in (list, tuple) or len(position) != 3:
        raise ValueError(f"{name} must be a length-3 list or tuple")
    return (
        _finite(position[0], f"{name}[0]"),
        _finite(position[1], f"{name}[1]"),
        _finite(position[2], f"{name}[2]"),
    )


def coulomb_constant(epsilon0: float = EPSILON_0) -> float:
    """Return Coulomb's constant ``k = 1 / (4 π ε₀)`` [N m² / C²]."""
    eps = _finite(epsilon0, "epsilon0", positive=True)
    return _finite_result(1.0 / (4.0 * math.pi * eps), "coulomb_constant")


def coulomb_force(
    q1_c: float,
    q2_c: float,
    separation_m: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return the signed Coulomb force ``F = k q1 q2 / r²`` [N].

    Positive ``F`` is repulsion; negative ``F`` is attraction.
    """
    q1 = _finite(q1_c, "q1_c")
    q2 = _finite(q2_c, "q2_c")
    radius = _finite(separation_m, "separation_m", positive=True)
    force = coulomb_constant(epsilon0) * q1 * q2 / (radius * radius)
    return _finite_result(force, "coulomb_force")


def coulomb_force_vector(
    q1_c: float,
    q2_c: float,
    position1_m,
    position2_m,
    epsilon0: float = EPSILON_0,
) -> tuple[float, float, float]:
    """Return the 3D force on charge 1 due to charge 2 [N].

    The force is parallel to ``position1 - position2``. Like-signed charges
    therefore repel.
    """
    q1 = _finite(q1_c, "q1_c")
    q2 = _finite(q2_c, "q2_c")
    p1 = _position3(position1_m, "position1_m")
    p2 = _position3(position2_m, "position2_m")
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    dz = p1[2] - p2[2]
    radius_sq = dx * dx + dy * dy + dz * dz
    if radius_sq <= 0.0:
        raise ValueError("charges must have a positive separation")
    radius = math.sqrt(radius_sq)
    scale = coulomb_constant(epsilon0) * q1 * q2 / (radius_sq * radius)
    return (
        _finite_result(scale * dx, "coulomb_force_vector[0]"),
        _finite_result(scale * dy, "coulomb_force_vector[1]"),
        _finite_result(scale * dz, "coulomb_force_vector[2]"),
    )


def point_charge_electric_field(
    charge_c: float,
    radius_m: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return the radial point-charge field ``E = k q / r²`` [V/m]."""
    charge = _finite(charge_c, "charge_c")
    radius = _finite(radius_m, "radius_m", positive=True)
    field = coulomb_constant(epsilon0) * charge / (radius * radius)
    return _finite_result(field, "point_charge_electric_field")


def point_charge_potential(
    charge_c: float,
    radius_m: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return the point-charge potential ``V = k q / r`` [V], zero at infinity."""
    charge = _finite(charge_c, "charge_c")
    radius = _finite(radius_m, "radius_m", positive=True)
    potential = coulomb_constant(epsilon0) * charge / radius
    return _finite_result(potential, "point_charge_potential")


def electrostatic_pair_energy(
    charge1_c: float,
    charge2_c: float,
    separation_m: float,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return pair potential energy ``U = k q1 q2 / r`` [J], zero at infinity."""
    charge1 = _finite(charge1_c, "charge1_c")
    charge2 = _finite(charge2_c, "charge2_c")
    radius = _finite(separation_m, "separation_m", positive=True)
    energy = coulomb_constant(epsilon0) * charge1 * charge2 / radius
    return _finite_result(energy, "electrostatic_pair_energy")


def charge_potential_energy(charge_c: float, potential_v: float) -> float:
    """Return the energy ``U = q V`` [J] of a charge in an electric potential."""
    charge = _finite(charge_c, "charge_c")
    potential = _finite(potential_v, "potential_v")
    return _finite_result(charge * potential, "charge_potential_energy")
