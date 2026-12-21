"""Independent rotational-dynamics closed-form reference (stdlib only).

SI units: metre (m), newton (N), newton metre (N m), kilogram (kg),
kilogram square metre (kg m²), radian per second (rad/s), radian per second
squared (rad/s²), joule (J), radian (rad).

Centripetal force stays in ``centripetal_reference``. The physical-pendulum
Steiner shift stays in ``physical_pendulum_steiner``. This module exposes
torque, standard moments of inertia, and the rigid-rotor relations.

Sign conventions
----------------
- Torque ``τ = r F sin θ`` uses the angle between the lever arm and the
  force. The returned torque is signed by that sine.
- ``τ = I α`` and ``L = I ω`` use a positive moment of inertia.
- Rotational kinetic energy ``K = (1/2) I ω²`` is nonnegative.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "angular_acceleration",
    "angular_momentum",
    "moment_of_inertia_hoop",
    "moment_of_inertia_point_mass",
    "moment_of_inertia_solid_cylinder",
    "moment_of_inertia_solid_sphere",
    "moment_of_inertia_thin_rod_center",
    "rotational_kinetic_energy",
    "rotational_work",
    "torque_from_force",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def torque_from_force(lever_m: float, force_n: float, angle_rad: float) -> float:
    """Return torque ``τ = r F sin θ`` [N m]."""
    lever = _finite(lever_m, "lever_m", nonnegative=True)
    force = _finite(force_n, "force_n")
    angle = _finite(angle_rad, "angle_rad")
    return _finite_result(lever * force * math.sin(angle), "torque_from_force")


def moment_of_inertia_point_mass(mass_kg: float, radius_m: float) -> float:
    """Return point-mass moment ``I = m r²`` [kg m²]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    radius = _finite(radius_m, "radius_m", nonnegative=True)
    return _finite_result(mass * radius * radius, "moment_of_inertia_point_mass")


def moment_of_inertia_thin_rod_center(mass_kg: float, length_m: float) -> float:
    """Return thin-rod center moment ``I = m L² / 12`` [kg m²]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    return _finite_result(mass * length * length / 12.0, "moment_of_inertia_thin_rod_center")


def moment_of_inertia_solid_cylinder(mass_kg: float, radius_m: float) -> float:
    """Return solid-cylinder axis moment ``I = (1/2) m R²`` [kg m²]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    return _finite_result(0.5 * mass * radius * radius, "moment_of_inertia_solid_cylinder")


def moment_of_inertia_solid_sphere(mass_kg: float, radius_m: float) -> float:
    """Return solid-sphere diameter moment ``I = (2/5) m R²`` [kg m²]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    return _finite_result(0.4 * mass * radius * radius, "moment_of_inertia_solid_sphere")


def moment_of_inertia_hoop(mass_kg: float, radius_m: float) -> float:
    """Return hoop axis moment ``I = m R²`` [kg m²]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    radius = _finite(radius_m, "radius_m", positive=True)
    return _finite_result(mass * radius * radius, "moment_of_inertia_hoop")


def angular_acceleration(torque_n_m: float, moment_kg_m2: float) -> float:
    """Return angular acceleration ``α = τ / I`` [rad/s²]."""
    torque = _finite(torque_n_m, "torque_n_m")
    moment = _finite(moment_kg_m2, "moment_kg_m2", positive=True)
    return _finite_result(torque / moment, "angular_acceleration")


def angular_momentum(moment_kg_m2: float, omega_rad_s: float) -> float:
    """Return angular momentum ``L = I ω`` [kg m²/s]."""
    moment = _finite(moment_kg_m2, "moment_kg_m2", positive=True)
    omega = _finite(omega_rad_s, "omega_rad_s")
    return _finite_result(moment * omega, "angular_momentum")


def rotational_kinetic_energy(moment_kg_m2: float, omega_rad_s: float) -> float:
    """Return rotational kinetic energy ``K = (1/2) I ω²`` [J]."""
    moment = _finite(moment_kg_m2, "moment_kg_m2", positive=True)
    omega = _finite(omega_rad_s, "omega_rad_s")
    return _finite_result(0.5 * moment * omega * omega, "rotational_kinetic_energy")


def rotational_work(torque_n_m: float, angle_rad: float) -> float:
    """Return rotational work ``W = τ θ`` [J] for a constant torque."""
    torque = _finite(torque_n_m, "torque_n_m")
    angle = _finite(angle_rad, "angle_rad")
    return _finite_result(torque * angle, "rotational_work")
