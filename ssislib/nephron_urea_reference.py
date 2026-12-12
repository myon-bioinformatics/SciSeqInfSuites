"""Closed-form nephron filtration, reabsorption, and medullary urea recycling reference."""

from ssislib.vacuum_validation import _finite


def nephron_urea_steady_state(
    *,
    production_rate_mmol_per_min: float = 0.3,
    gfr_l_per_min: float = 0.12,
    reabsorption_fraction: float = 0.5,
    recycle_fraction: float = 0.4,
) -> dict[str, float]:
    """Return steady-state plasma urea, renal clearance, excretion, and medullary recycle flux."""
    prod = _finite(production_rate_mmol_per_min, "production_rate_mmol_per_min", nonnegative=True)
    gfr = _finite(gfr_l_per_min, "gfr_l_per_min", positive=True)
    reabs = _finite(reabsorption_fraction, "reabsorption_fraction", nonnegative=True)
    recyc = _finite(recycle_fraction, "recycle_fraction", nonnegative=True)
    if reabs >= 1.0:
        raise ValueError("reabsorption_fraction must be < 1.0")
    if recyc > 1.0:
        raise ValueError("recycle_fraction must be <= 1.0")

    clearance = gfr * (1.0 - reabs)
    plasma_conc = prod / clearance
    filtered_load = gfr * plasma_conc
    reabsorbed_flux = reabs * filtered_load
    recycled_flux = recyc * reabsorbed_flux

    return {
        "plasma_urea_mmol_per_l": plasma_conc,
        "urea_clearance_l_per_min": clearance,
        "filtered_load_mmol_per_min": filtered_load,
        "reabsorbed_flux_mmol_per_min": reabsorbed_flux,
        "medullary_recycle_flux_mmol_per_min": recycled_flux,
        "excretion_rate_mmol_per_min": prod,
    }
