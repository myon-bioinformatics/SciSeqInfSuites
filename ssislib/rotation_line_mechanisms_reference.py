"""Closed-form kinematics for rotation→line / parallel-shaft mechanisms.

Covers Oldham coupling, scissor (lazy-tong) extension, Hoeken four-bar
coupler coordinates, and Cardan (internal) gear geometric parameters.
Pure diameter-theorem trig identities belong in Aoi; this module exposes
physical radii and planar kinematic maps for physics consumers. No animation.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite


def oldham_coupling_state(
    theta_rad: float,
    *,
    shaft_offset_m: float = 0.02,
) -> dict[str, float]:
    """Return 1:1 CV angular map and mid-disc center path for an Oldham coupling.

    Parallel shafts offset by ``shaft_offset_m`` (e). The floating mid-disc
    center orbits a circle of radius e/2 about the midpoint between shafts.
    Output angle equals input angle (constant-velocity 1:1 transmission).
    """
    theta = _finite(theta_rad, "theta_rad")
    e = _finite(shaft_offset_m, "shaft_offset_m", positive=True)
    half = 0.5 * e
    # Midpoint between shafts at origin; shafts at (±e/2, 0). Mid-disc center:
    return {
        "theta_out_rad": theta,
        "angular_ratio": 1.0,
        "mid_disc_x_m": half * math.cos(theta),
        "mid_disc_y_m": half * math.sin(theta),
        "mid_disc_orbit_radius_m": half,
        "shaft_offset_m": e,
    }


def scissor_lazy_tong_height(
    theta_rad: float,
    *,
    link_length_m: float = 0.1,
    pair_count: int = 4,
) -> dict[str, float]:
    """Return scissor / lazy-tong height h = n L sin(θ) vs opening angle.

    ``theta_rad`` is the acute half-angle between a link and the closed pack
    direction (0 = fully collapsed along the base). ``pair_count`` is n, the
    number of X-pairs along the extension axis. Width of one bay is L cos(θ).
    """
    theta = _finite(theta_rad, "theta_rad")
    if theta < 0.0 or theta > math.pi / 2.0:
        raise ValueError("theta_rad must lie in [0, π/2]")
    length = _finite(link_length_m, "link_length_m", positive=True)
    if type(pair_count) is not int or pair_count < 1:
        raise ValueError("pair_count must be a positive int")
    n = pair_count
    height = n * length * math.sin(theta)
    width = length * math.cos(theta)
    return {
        "height_m": height,
        "bay_width_m": width,
        "pair_count": float(n),
        "link_length_m": length,
        "theta_rad": theta,
    }


def _four_bar_output_angle(
    theta2: float,
    *,
    a: float,
    b: float,
    c: float,
    d: float,
    assembly: int,
) -> float:
    """Analytic rocker angle θ4 for a planar four-bar (Freudenstein / half-angle)."""
    # Vector loop: a e^{iθ2} + b e^{iθ3} = d + c e^{iθ4}
    # Eliminate θ3 → Freudenstein half-angle formula for θ4.
    k1 = d / a
    k2 = d / c
    k3 = (a * a - b * b + c * c + d * d) / (2.0 * a * c)
    A = math.cos(theta2) - k1 - k2 * math.cos(theta2) + k3
    B = -2.0 * math.sin(theta2)
    C = k1 - (k2 + 1.0) * math.cos(theta2) + k3
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        if disc > -1e-12:
            disc = 0.0
        else:
            raise ValueError("four-bar assembly unreachable at this crank angle")
    root = math.sqrt(disc)
    if abs(A) < 1e-15:
        # Degenerate linear case: B θ + C ≈ 0 in half-angle chart → use atan2 path.
        raise ValueError("singular four-bar Freudenstein coefficient")
    sign = 1.0 if assembly >= 0 else -1.0
    return 2.0 * math.atan2((-B + sign * root), (2.0 * A))


def hoeken_coupler_point(
    crank_angle_rad: float,
    *,
    crank_m: float = 1.0,
    coupler_m: float | None = None,
    rocker_m: float | None = None,
    ground_m: float | None = None,
    coupler_fraction: float = 2.0,
    assembly: int = -1,
) -> dict[str, float]:
    """Return Hoeken (Hoekens) straight-line linkage coupler-point coordinates.

    Default proportions are the classic approximate straight-line set
    a : b : c : d = 1 : 2.5 : 2.5 : 2. The tracing point lies on the coupler
    line at ``coupler_fraction`` · BC from joint B (default 2.0 ⇒ BP = 5a when
    BC = 2.5a, past joint C). Crank pivot at the origin; ground along +x.
    With the default open assembly (``assembly=-1``), crank angles near
    [π/2, 3π/2] yield an approximately constant-y stroke. Coordinates are
    planar [m].
    """
    theta2 = _finite(crank_angle_rad, "crank_angle_rad")
    a = _finite(crank_m, "crank_m", positive=True)
    b = _finite(2.5 * a if coupler_m is None else coupler_m, "coupler_m", positive=True)
    c = _finite(2.5 * a if rocker_m is None else rocker_m, "rocker_m", positive=True)
    d = _finite(2.0 * a if ground_m is None else ground_m, "ground_m", positive=True)
    frac = _finite(coupler_fraction, "coupler_fraction")
    if type(assembly) is not int or assembly == 0:
        raise ValueError("assembly must be a non-zero int (+1 or -1 branch)")

    theta4 = _four_bar_output_angle(theta2, a=a, b=b, c=c, d=d, assembly=assembly)
    # Joint B (crank–coupler) and joint C (coupler–rocker) from known angles.
    bx = a * math.cos(theta2)
    by = a * math.sin(theta2)
    cx = d + c * math.cos(theta4)
    cy = c * math.sin(theta4)
    px = bx + frac * (cx - bx)
    py = by + frac * (cy - by)
    return {
        "coupler_x_m": px,
        "coupler_y_m": py,
        "joint_b_x_m": bx,
        "joint_b_y_m": by,
        "joint_c_x_m": cx,
        "joint_c_y_m": cy,
        "theta4_rad": theta4,
        "crank_m": a,
        "coupler_m": b,
        "rocker_m": c,
        "ground_m": d,
    }


def cardan_gear_geometry(
    *,
    ring_pitch_radius_m: float = 0.05,
) -> dict[str, float]:
    """Return Cardan (internal) gear radii for diameter-line tracing.

    With a fixed ring of pitch radius R and a pinion of pitch radius R/2
    rolling inside it, a point on the pinion pitch circle traces a straight
    diameter of the ring (Cardan / Tusi couple). The pure diameter identity
    is owned by Aoi; here only the mechanism parameter map is exposed.
    """
    r_ring = _finite(ring_pitch_radius_m, "ring_pitch_radius_m", positive=True)
    r_pinion = 0.5 * r_ring
    return {
        "ring_pitch_radius_m": r_ring,
        "pinion_pitch_radius_m": r_pinion,
        "center_orbit_radius_m": r_pinion,
        "internal_teeth_ratio": 2.0,
        "traces_ring_diameter": 1.0,
    }
