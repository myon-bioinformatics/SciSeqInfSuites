"""Independent Compton scattering closed-form reference (stdlib only).

SI units: metre (m), joule (J), degree. Planck's constant, the electron
mass, and the speed of light are reused from ``exam_science_common``.

The Klein–Gordon Compton wavenumber stays in ``klein_gordon_reference``.
The exam solver ``compton_scattering`` calls this module.

Sign conventions
----------------
- Incident wavelength is positive. Scattering angle is in ``[0, 180]``
  degrees.
- Compton wavelength is ``h / (m_e c)``.
- Wavelength shift is ``λ_C (1 − cos θ)``.
- Recoil electron energy is the incident photon energy minus the scattered
  photon energy.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import C_LIGHT, H_PLANCK, M_ELECTRON
from ssislib.vacuum_validation import _finite

__all__ = (
    "compton_scattering_state",
    "compton_wavelength",
    "compton_wavelength_shift",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def compton_wavelength() -> float:
    """Return the Compton wavelength ``h / (m_e c)`` [m]."""
    return H_PLANCK / (M_ELECTRON * C_LIGHT)


def compton_wavelength_shift(angle_deg: float) -> float:
    """Return Compton shift ``λ_C (1 − cos θ)`` [m]."""
    angle = _finite(angle_deg, "angle_deg", nonnegative=True)
    if angle > 180.0:
        raise ValueError("angle_deg must be <= 180")
    shift = compton_wavelength() * (1.0 - math.cos(math.radians(angle)))
    return _finite_result(shift, "compton_wavelength_shift")


def compton_scattering_state(wavelength_m: float, angle_deg: float) -> dict[str, float]:
    """Return shifted wavelength and recoil electron energy."""
    wavelength = _finite(wavelength_m, "wavelength_m", positive=True)
    shift = compton_wavelength_shift(angle_deg)
    scattered = wavelength + shift
    energy_in = (H_PLANCK * C_LIGHT) / wavelength
    energy_out = (H_PLANCK * C_LIGHT) / scattered
    return {
        "delta_wavelength_m": shift,
        "scattered_wavelength_m": _finite_result(scattered, "scattered_wavelength_m"),
        "recoil_electron_energy_j": _finite_result(energy_in - energy_out, "recoil_electron_energy_j"),
    }
