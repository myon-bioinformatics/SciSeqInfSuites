"""Closed-form quantum photoelectric effect reference (photon energy and stopping potential).

SI units for the joule form: joule (J). The existing stopping-potential
solver stays in electronvolts. Photon energy in joules stays in
``photon_reference``.
"""

from ssislib.exam_science_common import E_CHARGE
from ssislib.vacuum_validation import _finite

HC_EV_NM = 1239.8419843320026


def photoelectric_max_kinetic_energy(
    photon_energy_j: float,
    work_function_j: float,
) -> float:
    """Return photoelectric maximum kinetic energy ``max(hf − φ, 0)`` [J]."""
    photon = _finite(photon_energy_j, "photon_energy_j", positive=True)
    work = _finite(work_function_j, "work_function_j", positive=True)
    if photon <= work:
        return 0.0
    return photon - work


def photoelectric_stopping_potential(
    *,
    wavelength_nm: float = 250.0,
    work_function_ev: float = 2.3,
) -> dict[str, float | bool]:
    """Return photon energy (eV), threshold wavelength (nm), max KE (eV and J), and stopping voltage (V)."""
    wl = _finite(wavelength_nm, "wavelength_nm", positive=True)
    phi = _finite(work_function_ev, "work_function_ev", positive=True)

    photon_ev = HC_EV_NM / wl
    threshold_nm = HC_EV_NM / phi
    emitted = photon_ev > phi
    max_ke_ev = max(0.0, photon_ev - phi)
    max_ke_j = photoelectric_max_kinetic_energy(
        photon_ev * E_CHARGE,
        phi * E_CHARGE,
    )

    return {
        "photon_energy_ev": photon_ev,
        "threshold_wavelength_nm": threshold_nm,
        "emitted": emitted,
        "max_ke_ev": max_ke_ev,
        "max_ke_j": max_ke_j,
        "stopping_voltage_v": max_ke_ev,
    }
