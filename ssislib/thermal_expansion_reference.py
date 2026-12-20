"""Independent thermal-expansion closed-form reference (stdlib only).

SI units: inverse kelvin (1/K) for expansion coefficients, metre (m), kelvin
(K), cubic metre (m³).

Isotropic volume assumption
---------------------------
Unless the caller supplies a volume coefficient ``β`` separately, this
module uses ``β = 3 α``. That identity holds for isotropic linear expansion:
each edge of a cube scales with ``α``, and the first-order volume change is
three times the linear change. Anisotropic crystals need a caller-supplied
``β``.

Sign conventions
----------------
- ``α`` and ``β`` may be signed. Most solids have positive coefficients;
  a negative coefficient contracts on heating.
- ``ΔT`` is signed. Heating is positive ``ΔT``.
- Linear change ``ΔL = α L0 ΔT`` is signed with ``α ΔT``.
- Volume change ``ΔV = β V0 ΔT`` is signed with ``β ΔT``.
- Original length and volume are positive. The expanded length and volume
  must remain positive.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "linear_expansion",
    "volume_expansion",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def linear_expansion(
    linear_coefficient_per_k: float,
    original_length_m: float,
    delta_temperature_k: float,
) -> float:
    """Return signed linear change ``ΔL = α L0 ΔT`` [m]."""
    alpha = _finite(linear_coefficient_per_k, "linear_coefficient_per_k")
    length = _finite(original_length_m, "original_length_m", positive=True)
    delta_t = _finite(delta_temperature_k, "delta_temperature_k")
    change = alpha * length * delta_t
    change = _finite_result(change, "linear_expansion")
    if length + change <= 0.0:
        raise ValueError("expanded length must remain positive")
    return change


def volume_expansion(
    original_volume_m3: float,
    delta_temperature_k: float,
    linear_coefficient_per_k: float | None = None,
    volume_coefficient_per_k: float | None = None,
) -> float:
    """Return signed volume change ``ΔV = β V0 ΔT`` [m³].

    If ``volume_coefficient_per_k`` is omitted, isotropic expansion uses
    ``β = 3 α`` from ``linear_coefficient_per_k``. If both coefficients are
    supplied, the caller-supplied ``β`` is used.
    """
    volume = _finite(original_volume_m3, "original_volume_m3", positive=True)
    delta_t = _finite(delta_temperature_k, "delta_temperature_k")
    if volume_coefficient_per_k is None:
        if linear_coefficient_per_k is None:
            raise ValueError("linear_coefficient_per_k or volume_coefficient_per_k is required")
        alpha = _finite(linear_coefficient_per_k, "linear_coefficient_per_k")
        beta = 3.0 * alpha
    else:
        beta = _finite(volume_coefficient_per_k, "volume_coefficient_per_k")
        if linear_coefficient_per_k is not None:
            _finite(linear_coefficient_per_k, "linear_coefficient_per_k")
    change = beta * volume * delta_t
    change = _finite_result(change, "volume_expansion")
    if volume + change <= 0.0:
        raise ValueError("expanded volume must remain positive")
    return change
