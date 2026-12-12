"""Closed-form Fraunhofer double-slit interference & diffraction reference."""

from ssislib.vacuum_validation import _finite


def double_slit_fringes(
    *,
    slit_sep_m: float = 2.0e-4,
    slit_width_m: float = 4.0e-5,
    wavelength_nm: float = 550.0,
    screen_dist_m: float = 1.5,
) -> dict[str, float]:
    """Return fringe spacing, first diffraction minimum, and missing-order ratio."""
    d = _finite(slit_sep_m, "slit_sep_m", positive=True)
    a = _finite(slit_width_m, "slit_width_m", positive=True)
    if a >= d:
        raise ValueError("slit_width_m must be < slit_sep_m")
    wl_m = _finite(wavelength_nm, "wavelength_nm", positive=True) * 1.0e-9
    dist = _finite(screen_dist_m, "screen_dist_m", positive=True)

    fringe_spacing = (wl_m * dist) / d
    diffraction_min_1 = (wl_m * dist) / a
    missing_order_ratio = d / a

    return {
        "fringe_spacing_m": fringe_spacing,
        "first_diffraction_min_m": diffraction_min_1,
        "missing_order_ratio": missing_order_ratio,
    }
