"""Independent blackbody closed-form reference (stdlib only).

SI units: kelvin (K), metre (m), watt per square metre (W/m²),
watt per cubic metre per steradian (W m⁻³ sr⁻¹). Planck's constant and the
speed of light are reused from ``exam_science_common``. Boltzmann's constant
is reused from ``kinetic_theory_reference.K_BOLTZMANN``.

Linearized radiative cooling stays in ``radiative_cooling_reference``. The
exam solvers ``planck_blackbody_radiation`` and ``stefan_boltzmann_cooling``
call this module.

Sign conventions
----------------
- Temperature is positive. Wavelength is positive.
- Stefan–Boltzmann exitance of a blackbody is ``σ T⁴``.
- Wien peak wavelength is ``b / T``.
- Planck spectral radiance uses ``expm1``. When ``h c / (λ k T) > 700``,
  the radiance is returned as 0 to avoid overflow, matching the exam solver.
- Net radiated power is ``ε σ A (T⁴ − T_env⁴)``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import C_LIGHT, H_PLANCK
from ssislib.kinetic_theory_reference import K_BOLTZMANN
from ssislib.vacuum_validation import _finite

STEFAN_BOLTZMANN = 5.670374419e-8
WIEN_DISPLACEMENT_M_K = 2.897771955e-3

__all__ = (
    "STEFAN_BOLTZMANN",
    "WIEN_DISPLACEMENT_M_K",
    "planck_spectral_radiance",
    "stefan_boltzmann_exitance",
    "stefan_boltzmann_net_power",
    "wien_peak_wavelength",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def stefan_boltzmann_exitance(temperature_k: float) -> float:
    """Return blackbody exitance ``σ T⁴`` [W/m²]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    return _finite_result(STEFAN_BOLTZMANN * temperature**4, "stefan_boltzmann_exitance")


def wien_peak_wavelength(temperature_k: float) -> float:
    """Return Wien peak wavelength ``b / T`` [m]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    return _finite_result(WIEN_DISPLACEMENT_M_K / temperature, "wien_peak_wavelength")


def planck_spectral_radiance(temperature_k: float, wavelength_m: float) -> float:
    """Return Planck spectral radiance [W m⁻³ sr⁻¹]."""
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    wavelength = _finite(wavelength_m, "wavelength_m", positive=True)
    exponent = (H_PLANCK * C_LIGHT) / (wavelength * K_BOLTZMANN * temperature)
    if exponent > 700.0:
        return 0.0
    radiance = (2.0 * H_PLANCK * C_LIGHT * C_LIGHT) / (
        (wavelength**5) * math.expm1(exponent)
    )
    return _finite_result(radiance, "planck_spectral_radiance")


def stefan_boltzmann_net_power(
    emissivity: float,
    area_m2: float,
    temperature_k: float,
    environment_k: float,
) -> float:
    """Return net power ``ε σ A (T⁴ − T_env⁴)`` [W]."""
    emissivity_value = _finite(emissivity, "emissivity", positive=True)
    if emissivity_value > 1.0:
        raise ValueError("emissivity must be <= 1.0")
    area = _finite(area_m2, "area_m2", positive=True)
    temperature = _finite(temperature_k, "temperature_k", positive=True)
    environment = _finite(environment_k, "environment_k", nonnegative=True)
    power = (
        emissivity_value
        * STEFAN_BOLTZMANN
        * area
        * (temperature**4 - environment**4)
    )
    return _finite_result(power, "stefan_boltzmann_net_power")
