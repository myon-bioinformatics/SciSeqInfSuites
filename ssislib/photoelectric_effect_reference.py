"""Closed-form quantum photoelectric effect reference (photon energy and stopping potential)."""

from ssislib.vacuum_validation import _finite

HC_EV_NM = 1239.8419843320026


def photoelectric_stopping_potential(
    *,
    wavelength_nm: float = 250.0,
    work_function_ev: float = 2.3,
) -> dict[str, float | bool]:
    """Return photon energy (eV), threshold wavelength (nm), max KE (eV), and stopping voltage (V)."""
    wl = _finite(wavelength_nm, "wavelength_nm", positive=True)
    phi = _finite(work_function_ev, "work_function_ev", positive=True)

    photon_ev = HC_EV_NM / wl
    threshold_nm = HC_EV_NM / phi
    emitted = photon_ev > phi
    max_ke_ev = max(0.0, photon_ev - phi)

    return {
        "photon_energy_ev": photon_ev,
        "threshold_wavelength_nm": threshold_nm,
        "emitted": emitted,
        "max_ke_ev": max_ke_ev,
        "stopping_voltage_v": max_ke_ev,
    }
