"""Closed-form rate and fractional saturation reference for cooperative Hill kinetics."""

from ssislib.vacuum_validation import _finite


def hill_kinetics_rate(
    substrate: float,
    *,
    v_max: float = 1.0,
    k_half: float = 0.5,
    hill_n: float = 2.0,
) -> dict[str, float]:
    """Return fractional saturation Y, reaction rate, and half-maximal sensitivity."""
    s = _finite(substrate, "substrate", nonnegative=True)
    vmax = _finite(v_max, "v_max", positive=True)
    kh = _finite(k_half, "k_half", positive=True)
    n = _finite(hill_n, "hill_n", positive=True)

    if s == 0.0:
        saturation = 0.0
    else:
        s_n = s**n
        kh_n = kh**n
        saturation = s_n / (kh_n + s_n)
    rate = vmax * saturation

    return {
        "substrate": s,
        "fractional_saturation": saturation,
        "rate": rate,
    }
