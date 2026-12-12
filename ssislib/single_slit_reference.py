"""Closed-form single-slit Fraunhofer diffraction minima reference."""

import math
from typing import Any

from ssislib.vacuum_validation import _finite


def single_slit_minima(
    *,
    slit_width_m: float = 1.0e-4,
    wavelength_m: float = 5.0e-7,
    screen_distance_m: float = 1.0,
    max_order: int = 3,
) -> dict[str, Any]:
    """Return single-slit dark fringe angles, screen positions, and central lobe width."""
    a = _finite(slit_width_m, "slit_width_m", positive=True)
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    dist = _finite(screen_distance_m, "screen_distance_m", positive=True)
    if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order <= 0:
        raise ValueError("max_order must be a positive integer")

    angles_rad: list[float] = []
    positions_m: list[float] = []
    for m in range(1, max_order + 1):
        sin_theta = (m * lam) / a
        if sin_theta >= 1.0:
            break
        theta = math.asin(sin_theta)
        angles_rad.append(theta)
        positions_m.append(dist * math.tan(theta))

    if not angles_rad:
        raise ValueError("wavelength_m must be smaller than slit_width_m to observe first minimum")

    return {
        "angles_rad": angles_rad,
        "positions_m": positions_m,
        "central_lobe_width_m": 2.0 * positions_m[0],
        "central_angular_width_rad": 2.0 * angles_rad[0],
    }
