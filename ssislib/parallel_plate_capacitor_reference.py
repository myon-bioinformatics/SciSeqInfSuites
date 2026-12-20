"""Independent parallel-plate capacitor closed-form reference (stdlib only).

SI units: farad (F), metre (m), square metre (m²), coulomb (C), volt (V),
joule (J). Vacuum permittivity ``ε₀`` is reused from
``maxwell_vacuum_reference.EPSILON_0``.

This is the root plate formula ``C = κ ε₀ A / d``. The partial-insertion
dielectric-slab model stays in ``ssislib/dielectric_capacitor_reference.py``
and the exam-wave dielectric functions. This module does not recompute that
insertion geometry.

Sign conventions
----------------
- Relative permittivity ``κ ≥ 1``. Vacuum is ``κ = 1``.
- Plate area and gap are positive.
- Charge ``Q = C V`` is signed with the voltage.
- Stored energy ``U = (1/2) C V² = Q² / (2 C)`` is nonnegative.
- Series and parallel combinations require positive capacitances, matching
  the series/parallel resistor pattern in ``circuit_law_reference``.
"""

from __future__ import annotations

import math

from ssislib.maxwell_vacuum_reference import EPSILON_0
from ssislib.vacuum_validation import _finite

__all__ = (
    "capacitor_charge",
    "capacitor_energy_from_charge",
    "capacitor_energy_from_voltage",
    "parallel_capacitance",
    "parallel_plate_capacitance",
    "series_capacitance",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _relative_permittivity(value: float) -> float:
    kappa = _finite(value, "relative_permittivity")
    if kappa < 1.0:
        raise ValueError("relative_permittivity must be >= 1")
    return kappa


def _positive_capacitances(capacitances_f, name: str) -> tuple[float, ...]:
    if type(capacitances_f) not in (list, tuple) or not capacitances_f:
        raise ValueError(f"{name} must be a nonempty list or tuple")
    return tuple(
        _finite(value, f"{name}[{index}]", positive=True)
        for index, value in enumerate(capacitances_f)
    )


def parallel_plate_capacitance(
    area_m2: float,
    separation_m: float,
    relative_permittivity: float = 1.0,
    epsilon0: float = EPSILON_0,
) -> float:
    """Return vacuum or dielectric plate capacitance ``C = κ ε₀ A / d`` [F]."""
    area = _finite(area_m2, "area_m2", positive=True)
    separation = _finite(separation_m, "separation_m", positive=True)
    kappa = _relative_permittivity(relative_permittivity)
    eps = _finite(epsilon0, "epsilon0", positive=True)
    capacitance = kappa * eps * area / separation
    return _finite_result(capacitance, "parallel_plate_capacitance")


def capacitor_charge(capacitance_f: float, voltage_v: float) -> float:
    """Return signed charge ``Q = C V`` [C]."""
    capacitance = _finite(capacitance_f, "capacitance_f", positive=True)
    voltage = _finite(voltage_v, "voltage_v")
    return _finite_result(capacitance * voltage, "capacitor_charge")


def capacitor_energy_from_voltage(capacitance_f: float, voltage_v: float) -> float:
    """Return stored energy ``U = (1/2) C V²`` [J]."""
    capacitance = _finite(capacitance_f, "capacitance_f", positive=True)
    voltage = _finite(voltage_v, "voltage_v")
    energy = 0.5 * capacitance * voltage * voltage
    return _finite_result(energy, "capacitor_energy_from_voltage")


def capacitor_energy_from_charge(charge_c: float, capacitance_f: float) -> float:
    """Return stored energy ``U = Q² / (2 C)`` [J]."""
    charge = _finite(charge_c, "charge_c")
    capacitance = _finite(capacitance_f, "capacitance_f", positive=True)
    energy = charge * charge / (2.0 * capacitance)
    return _finite_result(energy, "capacitor_energy_from_charge")


def series_capacitance(capacitances_f) -> float:
    """Return series capacitance ``1 / Σ(1/C_i)`` for positive capacitances [F]."""
    values = _positive_capacitances(capacitances_f, "capacitances_f")
    elastance = math.fsum(1.0 / value for value in values)
    return _finite_result(1.0 / elastance, "series_capacitance")


def parallel_capacitance(capacitances_f) -> float:
    """Return parallel capacitance as the sum of positive capacitances [F]."""
    values = _positive_capacitances(capacitances_f, "capacitances_f")
    return _finite_result(math.fsum(values), "parallel_capacitance")
