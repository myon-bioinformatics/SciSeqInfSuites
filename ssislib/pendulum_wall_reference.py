"""Independent pendulum-wall collision analytic reference (2001 UTokyo Physics Q1, stdlib only).

Models a bob of mass ``m`` on a string or rigid rod of length ``length`` released
from angle ``theta0`` and hitting a smooth vertical wall at angle ``theta`` past
the lowest point (moving upward and toward the wall).
"""

import math

from ssislib.collision_primitives import collide_rigid_boundary
from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.math_primitives import cos_diff
from ssislib.vacuum_validation import _finite


def _validate_angles(theta0, theta):
    theta0 = _finite(theta0, "theta0", positive=True)
    theta = _finite(theta, "theta", positive=True)
    if theta0 >= math.pi:
        raise ValueError("theta0 must be in (0, pi)")
    if theta >= math.pi / 2:
        raise ValueError("theta must be in (0, pi/2)")
    if cos_diff(theta, theta0) <= 0.0:
        raise ValueError("bob cannot reach wall angle theta from theta0")
    return theta0, theta


def _validate_restitution(e):
    e = _finite(e, "e", nonnegative=True)
    if e > 1.0:
        raise ValueError("e must be in [0, 1]")
    return e


def impact_speed(length, theta0, theta, g=STANDARD_GRAVITY_MPS2):
    """Speed just before hitting the wall: sqrt(2 * g * length * (cos(theta) - cos(theta0)))."""
    length = _finite(length, "length", positive=True)
    g = _finite(g, "g", positive=True)
    theta0, theta = _validate_angles(theta0, theta)
    return math.sqrt(2.0 * g * length * cos_diff(theta, theta0))


def string_post_impact_trajectory(length, theta0, theta, e, g=STANDARD_GRAVITY_MPS2):
    """Post-impact parabolic trajectory parameters (relative to pivot O) for a string-held bob."""
    v0 = impact_speed(length, theta0, theta, g=g)
    e = _validate_restitution(e)
    vx_after, vy_after = collide_rigid_boundary(
        (v0 * math.cos(theta), v0 * math.sin(theta)),
        (-1.0, 0.0),
        restitution=e,
    )["velocity_after"]
    x0 = length * math.sin(theta)
    y0 = -length * math.cos(theta)
    t_apex = vy_after / g
    return {
        "v0": v0,
        "vx_after": vx_after,
        "vy_after": vy_after,
        "t_apex": t_apex,
        "x_apex": x0 + vx_after * t_apex,
        "y_apex": y0 + 0.5 * vy_after * t_apex,
    }


def string_apex_restitution(theta0, theta):
    """Restitution e for a string-held bob whose post-impact parabolic apex lies directly below the pivot."""
    theta0, theta = _validate_angles(theta0, theta)
    return 1.0 / (2.0 * cos_diff(theta, theta0) * math.cos(theta))


def rod_impulse(m, length, theta0, theta, e=1.0, g=STANDARD_GRAVITY_MPS2):
    """Wall and rod impulses for general restitution e in [0, 1] when the string is replaced by a rigid rod."""
    m = _finite(m, "m", positive=True)
    e = _validate_restitution(e)
    v0 = impact_speed(length, theta0, theta, g=g)
    total_impulse = (1.0 + e) * m * v0
    wall_impulse = total_impulse / math.cos(theta)
    rod_impulse_val = total_impulse * math.tan(theta)
    return {
        "v0": v0,
        "e": e,
        "total_impulse": total_impulse,
        "wall_impulse": wall_impulse,
        "rod_impulse": rod_impulse_val,
    }


def rod_elastic_impulse(m, length, theta0, theta, g=STANDARD_GRAVITY_MPS2):
    """Wall and rod impulses for an elastic collision (e=1) when the string is replaced by a rigid rod."""
    return rod_impulse(m, length, theta0, theta, e=1.0, g=g)
