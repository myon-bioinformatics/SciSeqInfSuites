"""Closed-form tension in a polygonal (e.g. octagonal) tension chain.

Closed-form layer for github.io #1118.  The membrane modules
(``spherical_dome_membrane_reference`` /
``conical_dome_membrane_reference``) return the continuous ring
tension ``T = h * a`` for a circular parallel of radius ``a`` under
an outward radial line load ``h`` (force per unit arc length).  A
masonry dome on an octagonal plan does not have a circular chain:
the buried chain runs as straight segments between the ``n``
corners, so each segment carries more than the continuous value.

Model: a regular ``n``-gon whose vertices lie on the circle of
radius ``a`` (circumradius), straight chain segments between
adjacent vertices, and the outward thrust collected at each vertex.
The arc belonging to one vertex is ``2 pi a / n``, so the vertex
force is ``F = h * 2 pi a / n``.  Vertex equilibrium against the two
adjacent segment tensions ``T_seg`` (each inclined ``pi / n`` from
the tangent) gives ``2 T_seg sin(pi / n) = F``, hence

    T_seg = h a (pi / n) / sin(pi / n) = T_cont * (pi / n) / sin(pi / n)

The amplification ``(pi / n) / sin(pi / n)`` is ``1.0262`` for the
octagon (``n = 8``), ``1.1107`` for a square, and tends to ``1`` as
``n`` grows, recovering the continuous ring.  The segment chord is
``2 a sin(pi / n)`` and its midpoint sags inside the circle by
``a (1 - cos(pi / n))``, which is where a straight chain sits
relative to the circular parallel it restrains.

General formulas only: no building-specific dimensions, chain
material, or capacity claim.  Octagonal plan geometry itself is
Aoi's layer and discrete stacking / capacity comparison is FFS's;
this module is only the tension closed form and its ratio to the
continuous ring the membrane modules already return.
"""

import math

from ssislib.vacuum_validation import _finite

_MAX_SIDES = 360


def polygonal_chain_tension(
    *,
    parallel_radius_m: float = 10.0,
    radial_line_load_n_per_m: float = 1000.0,
    sides: int = 8,
) -> dict:
    """Segment tension of a regular-polygon chain restraining one parallel.

    ``radial_line_load_n_per_m`` is the outward horizontal thrust per
    unit arc length at the parallel (the ``h`` whose continuous ring
    tension is ``h * a``); pass ``ring_tension_n / parallel_radius_m``
    from a membrane state to convert that state.  A negative load is
    an inward thrust and returns a negative (compressive) segment
    force with ``regime == "compression"`` -- a real chain cannot
    push, so that sign is reported, not hidden.
    """
    a = _finite(parallel_radius_m, "parallel_radius_m", positive=True)
    h = _finite(radial_line_load_n_per_m, "radial_line_load_n_per_m")
    if type(sides) is not int or not 3 <= sides <= _MAX_SIDES:
        raise ValueError(f"sides must be an integer in 3..{_MAX_SIDES}")

    half_angle = math.pi / sides
    amplification = half_angle / math.sin(half_angle)
    continuous = h * a
    segment = continuous * amplification
    return {
        "parallel_radius_m": a,
        "radial_line_load_n_per_m": h,
        "sides": sides,
        "continuous_ring_tension_n": continuous,
        "segment_tension_n": segment,
        "amplification_ratio": amplification,
        "vertex_force_n": h * 2.0 * math.pi * a / sides,
        "chord_length_m": 2.0 * a * math.sin(half_angle),
        "sagitta_m": a * (1.0 - math.cos(half_angle)),
        "apothem_m": a * math.cos(half_angle),
        "regime": (
            "tension" if segment > 0.0
            else "compression" if segment < 0.0
            else "zero"
        ),
    }


def polygonal_chain_tension_ladder(
    *,
    parallel_radius_m: float = 10.0,
    radial_line_load_n_per_m: float = 1000.0,
    side_counts: tuple[int, ...] = (4, 6, 8, 12, 24, 96),
) -> dict:
    """Segment tension across polygon side counts at one thrust.

    Rows are the ``polygonal_chain_tension`` state per side count, so
    the workshop can draw the octagon against the circular limit:
    amplification decreases monotonically toward 1 as sides grow.
    """
    if type(side_counts) not in (list, tuple) or not side_counts:
        raise ValueError("side_counts must be a nonempty list or tuple")
    rows = [
        polygonal_chain_tension(
            parallel_radius_m=parallel_radius_m,
            radial_line_load_n_per_m=radial_line_load_n_per_m,
            sides=count,
        )
        for count in side_counts
    ]
    return {
        "parallel_radius_m": rows[0]["parallel_radius_m"],
        "radial_line_load_n_per_m": rows[0]["radial_line_load_n_per_m"],
        "continuous_ring_tension_n": rows[0]["continuous_ring_tension_n"],
        "rows": rows,
    }
