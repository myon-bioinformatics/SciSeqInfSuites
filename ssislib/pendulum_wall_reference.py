"""Independent pendulum-wall collision analytic reference (2001 UTokyo Physics Q1, stdlib only).

Models a bob of mass ``m`` on a string or rigid rod of length ``length`` released
from angle ``theta0`` and hitting a smooth vertical wall at angle ``theta`` past
the lowest point (moving upward and toward the wall).
"""

import math

from ssislib.vacuum_validation import _finite


def _validate_angles(theta0, theta):
    theta0 = _finite(theta0, "theta0", positive=True)
    theta = _finite(theta, "theta", positive=True)
    if theta0 > math.pi / 2:
        raise ValueError("theta0 must be in (0, pi/2]")
    if theta >= math.pi / 2:
        raise ValueError("theta must be in (0, pi/2)")
    if math.cos(theta) <= math.cos(theta0):
        raise ValueError("bob cannot reach wall angle theta from theta0")
    return theta0, theta


def impact_speed(length, theta0, theta, g=9.80665):
    """Speed just before hitting the wall: sqrt(2 * g * length * (cos(theta) - cos(theta0)))."""
    length = _finite(length, "length", positive=True)
    g = _finite(g, "g", positive=True)
    theta0, theta = _validate_angles(theta0, theta)
    return math.sqrt(2.0 * g * length * (math.cos(theta) - math.cos(theta0)))


def string_apex_restitution(theta0, theta):
    """Restitution e for a string-held bob whose post-impact parabolic apex lies directly below the pivot."""
    theta0, theta = _validate_angles(theta0, theta)
    e = 1.0 / (2.0 * (math.cos(theta) - math.cos(theta0)) * math.cos(theta))
    return e


def rod_elastic_impulse(m, length, theta0, theta, g=9.80665):
    """Wall and rod impulses for an elastic collision (e=1) when the string is replaced by a rigid rod."""
    m = _finite(m, "m", positive=True)
    v0 = impact_speed(length, theta0, theta, g=g)
    total_impulse = 2.0 * m * v0
    wall_impulse = total_impulse / math.cos(theta)
    rod_impulse = total_impulse * math.tan(theta)
    return {
        "v0": v0,
        "total_impulse": total_impulse,
        "wall_impulse": wall_impulse,
        "rod_impulse": rod_impulse,
    }
