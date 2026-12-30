"""Local terrain mechanics and passive elastic restraints (SI, stdlib only).

A terrain patch is locally z = h(x, y), with z up. Acceleration is relative
to a translating, nonrotating support. It is not a path, contact, or impact
solver: curvature, friction, separation and external work are caller data.
All material parameters are explicit; no anatomical coefficients or fitted
data are used. FFSS owns discrete time evolution.
"""

from __future__ import annotations

import math

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.hooke_law_reference import hooke_elastic_energy, hooke_force
from ssislib.vacuum_validation import _finite
from ssislib.work_energy_reference import gravitational_potential_energy, kinetic_energy

__all__ = (
    "terrain_acceleration",
    "unilateral_elastic_response",
    "mechanical_energy_balance",
)


def terrain_acceleration(
    gradient_x: float,
    gradient_y: float,
    *,
    support_acceleration_meters_per_second_squared: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gravity_meters_per_second_squared: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, tuple[float, float, float] | float]:
    """Project gravity minus support acceleration onto a local tangent plane.

    The gradients are dimensionless height derivatives. The normal is upward.
    Normal acceleration is signed, not a contact-force or attachment test.
    """
    gx = _finite(gradient_x, "gradient_x")
    gy = _finite(gradient_y, "gradient_y")
    g = _finite(gravity_meters_per_second_squared, "gravity", nonnegative=True)
    acceleration = support_acceleration_meters_per_second_squared
    if not isinstance(acceleration, (tuple, list)) or len(acceleration) != 3:
        raise ValueError("support acceleration must have three components")
    ax, ay, az = (_finite(v, "support acceleration") for v in acceleration)
    scale = _finite(math.hypot(gx, gy, 1.0), "normal magnitude", positive=True)
    normal = (-gx / scale, -gy / scale, 1.0 / scale)
    effective = (-ax, -ay, _finite(-g - az, "effective vertical acceleration"))
    normal_acceleration = _finite(sum(a * n for a, n in zip(effective, normal)),
                                  "normal acceleration")
    tangent = tuple(_finite(a - normal_acceleration * n, "tangent acceleration")
                    for a, n in zip(effective, normal))
    return {
        "unit_normal": normal,
        "tangent_meters_per_second_squared": tangent,
        "normal_meters_per_second_squared": normal_acceleration,
    }


def unilateral_elastic_response(
    extension_meters: float,
    extension_velocity_meters_per_second: float,
    *,
    stiffness_newtons_per_meter: float,
    damping_newtons_times_seconds_per_meter: float = 0.0,
) -> dict[str, float]:
    """Tension-only linear spring plus passive clipped viscous damping.

    Extension is signed relative to the slack length, positive when stretched.
    The restraint never pushes, including rapid shortening. Dissipated power
    is the negative of the difference between total and elastic force times
    extension velocity. At slack (extension <= 0), all forces are zero.
    """
    x = _finite(extension_meters, "extension_meters")
    v = _finite(extension_velocity_meters_per_second, "extension velocity")
    k = _finite(stiffness_newtons_per_meter, "stiffness", positive=True)
    c = _finite(damping_newtons_times_seconds_per_meter, "damping_newtons_times_seconds_per_meter", nonnegative=True)
    stretch = max(0.0, x)
    elastic_force = hooke_force(k, stretch)
    energy = hooke_elastic_energy(k, stretch)
    force = min(0.0, _finite(elastic_force - c * v, "restraint force")) if x > 0 else 0.0
    loss = _finite(-(force - elastic_force) * v, "dissipated power", nonnegative=True)
    return {
        "restoring_force_newtons": force,
        "elastic_energy_joules": energy,
        "dissipated_power_watts": loss,
    }


def mechanical_energy_balance(
    *,
    mass_kilograms: float,
    initial_speed_meters_per_second: float,
    final_speed_meters_per_second: float,
    initial_height_meters: float,
    final_height_meters: float,
    initial_elastic_energy_joules: float = 0.0,
    final_elastic_energy_joules: float = 0.0,
    external_work_joules: float = 0.0,
    dissipated_energy_joules: float = 0.0,
    gravity_meters_per_second_squared: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Check E_final - E_initial = W_external - E_dissipated, in joules.

    Kinetic energies are inertial-frame values and heights share a datum.
    External work excludes gravity and elastic work already represented by
    potentials. Moving supports may do external work. The caller supplies
    accumulated dissipation, not an instantaneous power or an inferred loss.
    """
    mass = _finite(mass_kilograms, "mass", positive=True)
    gravity = _finite(gravity_meters_per_second_squared, "gravity", positive=True)
    elastic_initial = _finite(initial_elastic_energy_joules, "initial elastic energy", nonnegative=True)
    elastic_final = _finite(final_elastic_energy_joules, "final elastic energy", nonnegative=True)
    work = _finite(external_work_joules, "external work")
    loss = _finite(dissipated_energy_joules, "dissipated energy", nonnegative=True)
    initial = _finite(kinetic_energy(mass, initial_speed_meters_per_second)
                      + gravitational_potential_energy(mass, initial_height_meters, gravity)
                      + elastic_initial, "initial energy")
    final = _finite(kinetic_energy(mass, final_speed_meters_per_second)
                    + gravitational_potential_energy(mass, final_height_meters, gravity)
                    + elastic_final, "final energy")
    residual = _finite((final - initial) - work + loss, "energy residual")
    return {
        "initial_mechanical_energy_joules": initial,
        "final_mechanical_energy_joules": final,
        "external_work_joules": work,
        "dissipated_energy_joules": loss,
        "residual_joules": residual,
    }
