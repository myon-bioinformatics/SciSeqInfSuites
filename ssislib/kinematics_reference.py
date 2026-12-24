"""Independent constant-acceleration kinematics closed-form reference (stdlib only).

SI units: metre (m), metre per second (m/s), metre per second squared
(m/s²), second (s), radian (rad). Standard gravity is reused from
``archimedes_buoyancy_reference.STANDARD_GRAVITY_MPS2``.

Viscous and quadratic-drag flight stay in their own modules. This module
exposes the constant-acceleration relations and level-ground projectile
results in vacuum.

Sign conventions
----------------
- Acceleration and velocity are signed along one axis.
- ``v = v0 + a t``, ``x = x0 + v0 t + (1/2) a t²``, ``v² = v0² + 2 a Δx``.
- Projectile launch angle is measured from the horizontal and lies in
  ``(0, π/2)``. Range, flight time, and maximum height assume launch and
  landing at the same height, with downward gravity positive in magnitude.
"""

from __future__ import annotations

import math

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite

__all__ = (
    "constant_acceleration_position",
    "constant_acceleration_velocity",
    "constant_acceleration_velocity_squared",
    "projectile_flight_time",
    "projectile_max_height",
    "projectile_range",
    "rest_drop_time",
)


def constant_acceleration_velocity(
    initial_velocity_mps: float,
    acceleration_mps2: float,
    time_s: float,
) -> float:
    """Return ``v = v0 + a t`` [m/s]."""
    velocity0 = _finite(initial_velocity_mps, "initial_velocity_mps")
    acceleration = _finite(acceleration_mps2, "acceleration_mps2")
    time = _finite(time_s, "time_s", nonnegative=True)
    return _finite(velocity0 + acceleration * time, "constant_acceleration_velocity")


def constant_acceleration_position(
    initial_position_m: float,
    initial_velocity_mps: float,
    acceleration_mps2: float,
    time_s: float,
) -> float:
    """Return ``x = x0 + v0 t + (1/2) a t²`` [m]."""
    position0 = _finite(initial_position_m, "initial_position_m")
    velocity0 = _finite(initial_velocity_mps, "initial_velocity_mps")
    acceleration = _finite(acceleration_mps2, "acceleration_mps2")
    time = _finite(time_s, "time_s", nonnegative=True)
    position = position0 + velocity0 * time + 0.5 * acceleration * time * time
    return _finite(position, "constant_acceleration_position")


def rest_drop_time(
    drop_m: float,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return the rest-drop time ``t = sqrt(2 h / g)`` [s].

    This inverts ``x = (1/2) g t²`` for a downward drop from rest.
    """
    drop = _finite(drop_m, "drop_m", nonnegative=True)
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    return _finite(math.sqrt(2.0 * drop / gravity), "rest_drop_time")


def constant_acceleration_velocity_squared(
    initial_velocity_mps: float,
    acceleration_mps2: float,
    displacement_m: float,
) -> float:
    """Return ``v² = v0² + 2 a Δx`` [(m/s)²]."""
    velocity0 = _finite(initial_velocity_mps, "initial_velocity_mps")
    acceleration = _finite(acceleration_mps2, "acceleration_mps2")
    displacement = _finite(displacement_m, "displacement_m")
    value = velocity0 * velocity0 + 2.0 * acceleration * displacement
    if value < 0.0:
        raise ValueError("velocity squared must be nonnegative")
    return _finite(value, "constant_acceleration_velocity_squared")


def _projectile_inputs(speed_mps: float, angle_rad: float, gravity_mps2: float):
    speed = _finite(speed_mps, "speed_mps", positive=True)
    angle = _finite(angle_rad, "angle_rad", positive=True)
    if angle >= 0.5 * math.pi:
        raise ValueError("angle_rad must be less than pi/2")
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    return speed, angle, gravity


def projectile_range(
    speed_mps: float,
    angle_rad: float,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return level-ground range ``R = v² sin(2θ) / g`` [m]."""
    speed, angle, gravity = _projectile_inputs(speed_mps, angle_rad, gravity_mps2)
    return _finite(speed * speed * math.sin(2.0 * angle) / gravity, "projectile_range")


def projectile_flight_time(
    speed_mps: float,
    angle_rad: float,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return level-ground flight time ``T = 2 v sin θ / g`` [s]."""
    speed, angle, gravity = _projectile_inputs(speed_mps, angle_rad, gravity_mps2)
    return _finite(2.0 * speed * math.sin(angle) / gravity, "projectile_flight_time")


def projectile_max_height(
    speed_mps: float,
    angle_rad: float,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return maximum height ``H = (v sin θ)² / (2 g)`` [m]."""
    speed, angle, gravity = _projectile_inputs(speed_mps, angle_rad, gravity_mps2)
    vertical = speed * math.sin(angle)
    return _finite(vertical * vertical / (2.0 * gravity), "projectile_max_height")
