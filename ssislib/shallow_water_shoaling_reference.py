"""Closed-form shallow-water wave speed and Green's law shoaling reference."""

import math

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def shallow_water_wave_speed(
    *,
    depth_m: float = 4000.0,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
    shelf_depth_m: float = 40.0,
    deep_amplitude_m: float = 0.5,
) -> dict[str, float]:
    """Return phase speeds c = sqrt(g h) and Green's law shoaling amplitude."""
    h1 = _finite(depth_m, "depth_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    h2 = _finite(shelf_depth_m, "shelf_depth_m", positive=True)
    amp1 = _finite(deep_amplitude_m, "deep_amplitude_m", nonnegative=True)

    sqrt_g = math.sqrt(g)
    c1 = sqrt_g * math.sqrt(h1)
    c2 = sqrt_g * math.sqrt(h2)
    shoaling_factor = (h1 / h2) ** 0.25
    amp2 = amp1 * shoaling_factor

    return {
        "deep_speed_mps": c1,
        "shelf_speed_mps": c2,
        "shoaling_factor": shoaling_factor,
        "shelf_amplitude_m": amp2,
    }
