"""Closed-form membrane forces in a conical dome shell.

Thin conical shell (a pointed-dome profile made of straight generators),
half-angle ``alpha`` between the axis of revolution and a generator, and
slant distance ``s`` measured along a generator from the apex.  The
parallel at ``s`` has radius ``r = s sin(alpha)`` and second principal
radius ``R2 = r / cos(alpha) = s tan(alpha)``; the meridional principal
radius is infinite.  Sign convention: membrane forces ``N`` are force
per unit length, tensile positive.

Self-weight (surface load ``q = rho * g * t`` per unit shell area) plus
uniform pressure ``p`` (positive internal), for a shell whose top edge
(oculus) sits at slant distance ``s0`` with a free meridional edge::

    N_s     = (s^2 - s0^2) / (2 s) * (p tan(alpha) - q / cos(alpha))
    N_theta = s tan(alpha) * (p - q sin(alpha))

``N_s`` follows from vertical equilibrium of the frustum above the
parallel (its weight is ``q pi sin(alpha) (s^2 - s0^2)``); ``N_theta``
follows from normal equilibrium ``N_theta / R2 = p - q sin(alpha)``,
since the generator is straight.  With ``s0 = 0`` these reduce to the
closed cone ``N_s = -q s / (2 cos(alpha))`` under self-weight and
``N_s = p s tan(alpha) / 2``, ``N_theta = p s tan(alpha)`` under pressure.

Unlike the spherical shell (``spherical_dome_membrane_reference``),
whose self-weight hoop force turns tensile below
``phi ~= 51.83 deg``, the conical self-weight hoop force is compressive
at every parallel: a pointed profile has no tensile hoop zone for a
buried chain to restrain, although the compressive meridian still
thrusts outward at the springing and a tension ring there must carry
``T = -N_s sin(alpha) r``.

General formulas only: no site-specific (e.g. Brunelleschi) dimensions,
which need primary-source confirmation before use.  This is the SSIS
closed-form layer for github.io #1118; discrete ring stacking belongs
to FluidFullSpeedSimulation and octagonal geometry to Aoi.  Membrane
theory only: bending and edge effects at the oculus/springing, and any
discrete masonry or chain capacity, are out of scope.
"""

import math

from ssislib.vacuum_validation import _finite


def _half_angle(alpha_rad: float) -> float:
    alpha = _finite(alpha_rad, "half_angle_rad", positive=True)
    if alpha >= math.pi / 2.0:
        raise ValueError(
            "half_angle_rad must be < pi/2 (a flat disk carries no membrane load)"
        )
    return alpha


def _slant_distances(slant_m: float, top_slant_m: float) -> tuple[float, float]:
    slant = _finite(slant_m, "slant_distance_m", positive=True)
    top = _finite(top_slant_m, "top_slant_distance_m", nonnegative=True)
    if top > slant:
        raise ValueError("top_slant_distance_m must not exceed slant_distance_m")
    return slant, top


def _surface_load_state(slant, top, alpha, q, pressure, thickness=None) -> dict[str, float | str]:
    """One force solution; stresses are defined only when thickness is known."""
    sin_alpha, cos_alpha = math.sin(alpha), math.cos(alpha)
    tan_alpha = sin_alpha / cos_alpha
    radius = slant * sin_alpha
    n_s = (slant * slant - top * top) / (2.0 * slant) * (pressure * tan_alpha - q / cos_alpha)
    n_theta = slant * tan_alpha * (pressure - q * sin_alpha)
    return {
        "half_angle_rad": alpha,
        "slant_distance_m": slant,
        "top_slant_distance_m": top,
        "parallel_radius_m": radius,
        "second_principal_radius_m": slant * tan_alpha,
        "surface_load_n_m2": q,
        "frustum_weight_n": q * math.pi * sin_alpha * (slant * slant - top * top),
        "n_s_n_per_m": n_s,
        "n_theta_n_per_m": n_theta,
        **({"sigma_s_pa": n_s / thickness, "sigma_theta_pa": n_theta / thickness}
           if thickness is not None else {}),
        "hoop_regime": "tensile" if n_theta > 0.0 else "compressive" if n_theta < 0.0 else "zero",
        "horizontal_thrust_n_per_m": -n_s * sin_alpha,
        "ring_tension_n": -n_s * sin_alpha * radius,
    }


def conical_dome_membrane_from_surface_load(
    slant_distance_m: float,
    *,
    half_angle_rad: float,
    surface_load_newtons_per_square_meter: float,
    pressure_pa: float = 0.0,
    top_slant_distance_m: float = 0.0,
) -> dict[str, float | str]:
    """Membrane and continuous ring forces for directly supplied self-weight per area.

    The surface load is N/m² and may be zero. No material density, gravity
    or thickness is inferred; stresses therefore are not returned. Pressure,
    geometry, sign convention and ring tension use the same closed form as
    conical_dome_membrane_state. This is not a discrete masonry or chain
    capacity model.
    """
    slant, top = _slant_distances(slant_distance_m, top_slant_distance_m)
    alpha = _half_angle(half_angle_rad)
    q = _finite(surface_load_newtons_per_square_meter,
                "surface_load_newtons_per_square_meter", nonnegative=True)
    pressure = _finite(pressure_pa, "pressure_pa")
    return _surface_load_state(slant, top, alpha, q, pressure)


def conical_dome_membrane_state(
    slant_distance_m: float = 1.0,
    *,
    half_angle_rad: float = math.pi / 6.0,
    top_slant_distance_m: float = 0.0,
    thickness_m: float = 0.05,
    density_kg_m3: float = 2000.0,
    gravity_m_s2: float = 9.80665,
    pressure_pa: float = 0.0,
) -> dict[str, float | str]:
    """Membrane forces/stresses at slant distance ``s`` and the ring tension there.

    ``ring_tension_n`` is the tension a ring at this parallel must carry
    to balance the horizontal component of ``N_s``:
    ``T = -N_s * sin(alpha) * r`` (positive = tension needed, i.e.
    outward thrust from a compressive meridian).
    """
    slant, top = _slant_distances(slant_distance_m, top_slant_distance_m)
    alpha = _half_angle(half_angle_rad)
    thickness = _finite(thickness_m, "thickness_m", positive=True)
    density = _finite(density_kg_m3, "density_kg_m3", nonnegative=True)
    gravity = _finite(gravity_m_s2, "gravity_m_s2", nonnegative=True)
    pressure = _finite(pressure_pa, "pressure_pa")

    q = density * gravity * thickness  # N/m^2 of shell surface
    return _surface_load_state(slant, top, alpha, q, pressure, thickness)
