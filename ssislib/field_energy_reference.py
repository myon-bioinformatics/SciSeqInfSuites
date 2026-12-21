"""Independent electromagnetic field-energy closed-form reference (stdlib only).

SI units: volt per metre (V/m), tesla (T), cubic metre (m³), coulomb metre
(C m), ampere square metre (A m²), joule (J), joule per cubic metre (J/m³).
Vacuum permittivity and permeability are reused from
``maxwell_vacuum_reference``.

Capacitor stored energy stays in ``parallel_plate_capacitor_reference``.
Inductor stored energy stays in ``faraday_induction_reference``.

Sign conventions
----------------
- Electric energy density ``u_E = (1/2) ε E²`` and magnetic energy density
  ``u_B = B² / (2 μ)`` are nonnegative.
- Dipole energies use the angle between the dipole moment and the field.
  ``U = −p E cos θ`` and ``U = −μ B cos θ``. Alignment (``θ = 0``) is the
  energy minimum.
"""

from __future__ import annotations

import math

from ssislib.maxwell_vacuum_reference import EPSILON_0, MU_0
from ssislib.vacuum_validation import _finite

__all__ = (
    "electric_dipole_energy",
    "electric_energy_density",
    "magnetic_dipole_energy",
    "magnetic_energy_density",
    "uniform_field_energy",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def electric_energy_density(field_v_m: float, epsilon: float = EPSILON_0) -> float:
    """Return electric energy density ``u = (1/2) ε E²`` [J/m³]."""
    field = _finite(field_v_m, "field_v_m")
    permittivity = _finite(epsilon, "epsilon", positive=True)
    return _finite_result(0.5 * permittivity * field * field, "electric_energy_density")


def magnetic_energy_density(field_t: float, mu: float = MU_0) -> float:
    """Return magnetic energy density ``u = B² / (2 μ)`` [J/m³]."""
    field = _finite(field_t, "field_t")
    permeability = _finite(mu, "mu", positive=True)
    return _finite_result(field * field / (2.0 * permeability), "magnetic_energy_density")


def uniform_field_energy(energy_density_j_m3: float, volume_m3: float) -> float:
    """Return uniform-field energy ``U = u V`` [J]."""
    density = _finite(energy_density_j_m3, "energy_density_j_m3", nonnegative=True)
    volume = _finite(volume_m3, "volume_m3", positive=True)
    return _finite_result(density * volume, "uniform_field_energy")


def electric_dipole_energy(
    dipole_c_m: float,
    field_v_m: float,
    angle_rad: float,
) -> float:
    """Return electric dipole energy ``U = −p E cos θ`` [J]."""
    dipole = _finite(dipole_c_m, "dipole_c_m")
    field = _finite(field_v_m, "field_v_m")
    angle = _finite(angle_rad, "angle_rad")
    return _finite_result(-dipole * field * math.cos(angle), "electric_dipole_energy")


def magnetic_dipole_energy(
    moment_a_m2: float,
    field_t: float,
    angle_rad: float,
) -> float:
    """Return magnetic dipole energy ``U = −μ B cos θ`` [J]."""
    moment = _finite(moment_a_m2, "moment_a_m2")
    field = _finite(field_t, "field_t")
    angle = _finite(angle_rad, "angle_rad")
    return _finite_result(-moment * field * math.cos(angle), "magnetic_dipole_energy")
