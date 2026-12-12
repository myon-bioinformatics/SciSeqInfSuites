"""Closed-form hemoglobin-oxygen Hill dissociation curve with Bohr pH shift."""

from ssislib.vacuum_validation import _finite


def hemoglobin_bohr_saturation(
    po2_mmhg: float,
    *,
    ph: float = 7.4,
    p50_ref_mmhg: float = 26.8,
    bohr_coeff: float = -0.48,
    hill_n: float = 2.8,
    o2_capacity_ml_per_dl: float = 20.1,
) -> dict[str, float]:
    """Return Bohr-shifted P50, fractional saturation S(PO2), and O2 content."""
    po2 = _finite(po2_mmhg, "po2_mmhg", nonnegative=True)
    ph_val = _finite(ph, "ph", positive=True)
    p50_ref = _finite(p50_ref_mmhg, "p50_ref_mmhg", positive=True)
    bohr = _finite(bohr_coeff, "bohr_coeff")
    n = _finite(hill_n, "hill_n", positive=True)
    cap = _finite(o2_capacity_ml_per_dl, "o2_capacity_ml_per_dl", positive=True)

    p50 = p50_ref * (10.0 ** (bohr * (ph_val - 7.4)))
    if po2 == 0.0:
        sat = 0.0
    else:
        p_n = po2**n
        sat = p_n / (p50**n + p_n)

    return {
        "po2_mmhg": po2,
        "p50_mmhg": p50,
        "saturation": sat,
        "o2_content_ml_per_dl": cap * sat,
    }
