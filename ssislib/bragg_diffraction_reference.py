"""Closed-form Bragg X-ray diffraction reference for crystal lattice planes."""

import math

from ssislib.math_primitives import clamp_unit
from ssislib.simulation_inputs import validate_positive_int
from ssislib.vacuum_validation import _finite


def bragg_diffraction_angles(
    *,
    lattice_d_nm: float = 0.282,
    wavelength_nm: float = 0.154,
    max_order: int = 3,
) -> dict[str, float | int | list[float]]:
    """Return max diffraction order and exact Bragg angles (deg) up to max_order."""
    d = _finite(lattice_d_nm, "lattice_d_nm", positive=True)
    wl = _finite(wavelength_nm, "wavelength_nm", positive=True)
    max_order = validate_positive_int(max_order, "max_order")

    max_observable = int(math.floor((2.0 * d) / wl))
    angles_deg: list[float] = []
    two_theta_deg: list[float] = []
    for n in range(1, min(max_order, max_observable) + 1):
        sin_th = (n * wl) / (2.0 * d)
        th_deg = math.degrees(math.asin(clamp_unit(sin_th)))
        angles_deg.append(th_deg)
        two_theta_deg.append(2.0 * th_deg)

    return {
        "max_observable_order": max_observable,
        "angles_deg": angles_deg,
        "two_theta_deg": two_theta_deg,
    }
