"""Spherical vs conical dome membrane comparison at one springing.

Closed-form layer for github.io #1118.  The spherical shell
(``spherical_dome_membrane_reference``) and the conical shell
(``conical_dome_membrane_reference``) are each already implemented;
what the workshop assembly still needs is the two profiles read side
by side under matched conditions, because the pointed profile is the
one whose self-weight hoop force never turns tensile.  This module
only matches the conditions and differences the two canonical states;
it reimplements neither formula.

Matching convention: both shells share the springing (base parallel)
radius ``a`` and the surface load ``q``.  The sphere is fixed by its
springing polar angle ``phi_s`` (radius ``R = a / sin(phi_s)``); the
cone by its half-angle ``alpha``, defaulting to ``phi_s`` so the
generator is tangent to the sphere at the springing.  Samples are
taken at matched parallel radii ``f * a`` for fractions ``f`` in
``(0, 1]``: on the sphere ``phi = asin(f * sin(phi_s))``, on the cone
slant ``s = f * a / sin(alpha)``.  Membrane theory only, general
formulas only: no building-specific dimensions, no discrete masonry
or chain capacity (FFS owns those), no octagonal geometry (Aoi).
"""

import math

from ssislib.conical_dome_membrane_reference import (
    conical_dome_membrane_from_surface_load,
)
from ssislib.spherical_dome_membrane_reference import (
    spherical_dome_membrane_from_surface_load,
)
from ssislib.vacuum_validation import _finite

_MAX_SAMPLES = 401


def dome_profile_comparison(
    *,
    springing_radius_m: float = 10.0,
    springing_angle_rad: float = math.pi / 3.0,
    cone_half_angle_rad: float | None = None,
    surface_load_newtons_per_square_meter: float = 8000.0,
    sample_count: int = 25,
) -> dict:
    """Compare spherical and conical membrane forces at matched parallels.

    Returns the matched geometry, one sample row per parallel radius
    fraction (meridional/hoop forces and ring tension for both
    profiles, plus the hoop difference conical minus spherical), and
    the springing row singled out.  ``spherical_hoop_tensile_at_springing``
    and ``conical_hoop_tensile_anywhere`` state the sign contrast the
    comparison exists to show; under self-weight alone the conical
    hoop force is compressive at every parallel, so the second is
    ``False`` whenever ``q > 0``.
    """
    a = _finite(springing_radius_m, "springing_radius_m", positive=True)
    phi_s = _finite(springing_angle_rad, "springing_angle_rad", positive=True)
    if phi_s > math.pi / 2.0:
        raise ValueError(
            "springing_angle_rad must be <= pi/2 "
            "(past the equator the parallel radius shrinks again)"
        )
    alpha = phi_s if cone_half_angle_rad is None else _finite(
        cone_half_angle_rad, "cone_half_angle_rad", positive=True)
    if alpha >= math.pi / 2.0:
        raise ValueError(
            "cone_half_angle_rad must be < pi/2 "
            "(a hemisphere springing has no tangent cone; pass alpha explicitly)")
    q = _finite(surface_load_newtons_per_square_meter,
                "surface_load_newtons_per_square_meter", nonnegative=True)
    if type(sample_count) is not int or not 2 <= sample_count <= _MAX_SAMPLES:
        raise ValueError(f"sample_count must be an integer in 2..{_MAX_SAMPLES}")

    sphere_radius = a / math.sin(phi_s)
    samples = []
    for i in range(sample_count):
        fraction = (i + 1) / sample_count
        parallel = fraction * a
        phi = math.asin(min(1.0, fraction * math.sin(phi_s)))
        sphere = spherical_dome_membrane_from_surface_load(
            phi, radius_m=sphere_radius,
            surface_load_newtons_per_square_meter=q)
        cone = conical_dome_membrane_from_surface_load(
            parallel / math.sin(alpha), half_angle_rad=alpha,
            surface_load_newtons_per_square_meter=q)
        samples.append({
            "parallel_fraction": fraction,
            "parallel_radius_m": parallel,
            "spherical_phi_rad": phi,
            "spherical_n_phi_n_per_m": sphere["n_phi_n_per_m"],
            "spherical_n_theta_n_per_m": sphere["n_theta_n_per_m"],
            "spherical_ring_tension_n": sphere["ring_tension_n"],
            "conical_n_s_n_per_m": cone["n_s_n_per_m"],
            "conical_n_theta_n_per_m": cone["n_theta_n_per_m"],
            "conical_ring_tension_n": cone["ring_tension_n"],
            "hoop_difference_n_per_m":
                cone["n_theta_n_per_m"] - sphere["n_theta_n_per_m"],
        })
    springing = samples[-1]
    return {
        "springing_radius_m": a,
        "springing_angle_rad": phi_s,
        "sphere_radius_m": sphere_radius,
        "cone_half_angle_rad": alpha,
        "tangent_matched": alpha == phi_s,
        "surface_load_n_m2": q,
        "sample_count": sample_count,
        "spherical_hoop_tensile_at_springing":
            springing["spherical_n_theta_n_per_m"] > 0.0,
        "conical_hoop_tensile_anywhere":
            any(row["conical_n_theta_n_per_m"] > 0.0 for row in samples),
        "springing": springing,
        "samples": samples,
    }
