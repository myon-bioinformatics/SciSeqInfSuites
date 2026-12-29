"""Closed-form rigid-body rolling-without-slipping reference on an incline."""

import math

from ssislib.exam_science_common import EXAM_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def rolling_incline_kinematics(
    *,
    mass_kg: float = 1.0,
    radius_m: float = 0.1,
    shape_factor: float = 0.5,
    incline_deg: float = 30.0,
    length_m: float = 2.0,
    g_mps2: float = EXAM_GRAVITY_MPS2,
) -> dict[str, float]:
    """Return acceleration, bottom speed, transit time, and KE split for rolling down an incline."""
    m = _finite(mass_kg, "mass_kg", positive=True)
    _finite(radius_m, "radius_m", positive=True)
    c_shape = _finite(shape_factor, "shape_factor", nonnegative=True)
    angle = _finite(incline_deg, "incline_deg", positive=True)
    if angle >= 90.0:
        raise ValueError("incline_deg must be in (0, 90)")
    length = _finite(length_m, "length_m", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)

    sin_th = math.sin(math.radians(angle))
    accel = (g * sin_th) / (1.0 + c_shape)
    v_bottom = math.sqrt(2.0 * accel * length)
    t_bottom = math.sqrt((2.0 * length) / accel)
    ke_trans = 0.5 * m * v_bottom * v_bottom
    ke_rot = c_shape * ke_trans

    return {
        "acceleration_mps2": accel,
        "bottom_speed_mps": v_bottom,
        "bottom_time_s": t_bottom,
        "translational_ke_j": ke_trans,
        "rotational_ke_j": ke_rot,
        "total_energy_j": ke_trans + ke_rot,
    }
