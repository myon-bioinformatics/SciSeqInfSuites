"""Closed-form Hagen-Poiseuille laminar pipe flow reference."""

import math

from ssislib.vacuum_validation import _finite


def poiseuille_pipe_flow(
    *,
    radius_m: float = 0.005,
    length_m: float = 1.0,
    viscosity_pa_s: float = 0.0035,
    pressure_drop_pa: float = 1000.0,
) -> dict[str, float]:
    """Return volumetric flow rate, max/avg velocity, and wall shear stress."""
    r = _finite(radius_m, "radius_m", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    eta = _finite(viscosity_pa_s, "viscosity_pa_s", positive=True)
    dp = _finite(pressure_drop_pa, "pressure_drop_pa", nonnegative=True)

    q_flow = (math.pi * (r**4) * dp) / (8.0 * eta * length)
    v_max = (dp * r * r) / (4.0 * eta * length)
    v_avg = 0.5 * v_max
    wall_shear = (dp * r) / (2.0 * length)

    return {
        "flow_rate_m3_s": q_flow,
        "v_max_mps": v_max,
        "v_avg_mps": v_avg,
        "wall_shear_stress_pa": wall_shear,
    }
