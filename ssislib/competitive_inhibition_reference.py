"""Closed-form enzyme kinetics reference with competitive inhibition."""

from ssislib.vacuum_validation import _finite


def competitive_inhibition_rate(
    substrate: float,
    *,
    v_max: float = 1.0,
    k_m: float = 0.2,
    inhibitor: float = 0.5,
    k_i: float = 0.25,
) -> dict[str, float]:
    """Return apparent Km, inhibited reaction rate, and relative activity ratio."""
    s = _finite(substrate, "substrate", nonnegative=True)
    vmax = _finite(v_max, "v_max", positive=True)
    km = _finite(k_m, "k_m", positive=True)
    inh = _finite(inhibitor, "inhibitor", nonnegative=True)
    ki = _finite(k_i, "k_i", positive=True)

    km_app = km * (1.0 + inh / ki)
    rate_inhibited = (vmax * s) / (km_app + s) if s > 0.0 else 0.0
    rate_uninhibited = (vmax * s) / (km + s) if s > 0.0 else 0.0
    activity_ratio = (rate_inhibited / rate_uninhibited) if rate_uninhibited > 0.0 else 1.0

    return {
        "k_m_apparent": km_app,
        "rate_inhibited": rate_inhibited,
        "rate_uninhibited": rate_uninhibited,
        "activity_ratio": activity_ratio,
    }
