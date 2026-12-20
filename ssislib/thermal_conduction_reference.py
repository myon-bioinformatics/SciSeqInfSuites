"""Independent Fourier conduction closed-form reference (stdlib only).

SI units: watt per metre kelvin (W m⁻¹ K⁻¹), metre (m), square metre (m²),
kelvin (K), watt (W), kelvin per watt (K/W).

The 1D diffusion mode stays in ``heat_diffusion_1d_reference``. This module
exposes the steady plane-wall heat current.

Sign conventions
----------------
- Heat current ``H = k A (T_hot − T_cold) / L`` is positive when
  ``T_hot > T_cold``. The two temperatures are caller labels; the returned
  current is signed by ``T_hot − T_cold``.
- Thermal resistance ``R = L / (k A)`` is positive, so ``H = ΔT / R``.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "conduction_heat_current",
    "plane_wall_thermal_resistance",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def plane_wall_thermal_resistance(
    conductivity_w_per_m_k: float,
    area_m2: float,
    thickness_m: float,
) -> float:
    """Return plane-wall thermal resistance ``R = L / (k A)`` [K/W]."""
    conductivity = _finite(conductivity_w_per_m_k, "conductivity_w_per_m_k", positive=True)
    area = _finite(area_m2, "area_m2", positive=True)
    thickness = _finite(thickness_m, "thickness_m", positive=True)
    return _finite_result(thickness / (conductivity * area), "plane_wall_thermal_resistance")


def conduction_heat_current(
    conductivity_w_per_m_k: float,
    area_m2: float,
    thickness_m: float,
    temperature_hot_k: float,
    temperature_cold_k: float,
) -> float:
    """Return steady heat current ``H = k A (T_hot − T_cold) / L`` [W]."""
    resistance = plane_wall_thermal_resistance(
        conductivity_w_per_m_k, area_m2, thickness_m
    )
    hot = _finite(temperature_hot_k, "temperature_hot_k", positive=True)
    cold = _finite(temperature_cold_k, "temperature_cold_k", positive=True)
    return _finite_result((hot - cold) / resistance, "conduction_heat_current")
