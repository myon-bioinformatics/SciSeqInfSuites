"""Independent nuclear mass-defect and binding-energy closed-form reference (stdlib only).

SI units: kilogram (kg), joule (J). The speed of light is reused from
``exam_science_common.C_LIGHT``. Proton, neutron, and nuclear masses are
caller inputs. This module ships no nuclide table and no hardcoded
binding-energy dataset.

Sign conventions
----------------
- Nucleon counts ``Z`` and ``N`` are nonnegative integers with ``A = Z + N > 0``.
- Mass defect ``Δm = Z m_p + N m_n − M_nucleus`` is returned as a signed
  value. A bound nucleus has ``Δm > 0``. An unbound or hypothetical input
  with ``M_nucleus`` larger than the free-nucleon mass may return a negative
  defect; that signed value is kept rather than rejected.
- Binding energy ``E = Δm c²`` therefore carries the same sign as ``Δm``.
- Binding energy per nucleon is ``E / A``.
- Rest energy ``E = m c²`` uses a positive mass and the same ``c``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import C_LIGHT
from ssislib.vacuum_validation import _finite

__all__ = (
    "binding_energy",
    "binding_energy_per_nucleon",
    "mass_defect",
    "mass_energy",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _nucleon_count(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def mass_defect(
    proton_count: int,
    neutron_count: int,
    proton_mass_kg: float,
    neutron_mass_kg: float,
    nucleus_mass_kg: float,
) -> float:
    """Return signed mass defect ``Δm = Z mp + N mn − M_nucleus`` [kg]."""
    z = _nucleon_count(proton_count, "proton_count")
    n = _nucleon_count(neutron_count, "neutron_count")
    if z + n <= 0:
        raise ValueError("nucleon number A = Z+N must be positive")
    proton_mass = _finite(proton_mass_kg, "proton_mass_kg", positive=True)
    neutron_mass = _finite(neutron_mass_kg, "neutron_mass_kg", positive=True)
    nucleus_mass = _finite(nucleus_mass_kg, "nucleus_mass_kg", positive=True)
    defect = z * proton_mass + n * neutron_mass - nucleus_mass
    return _finite_result(defect, "mass_defect")


def binding_energy(
    proton_count: int,
    neutron_count: int,
    proton_mass_kg: float,
    neutron_mass_kg: float,
    nucleus_mass_kg: float,
) -> float:
    """Return signed binding energy ``E = Δm c²`` [J] using ``C_LIGHT``."""
    defect = mass_defect(
        proton_count,
        neutron_count,
        proton_mass_kg,
        neutron_mass_kg,
        nucleus_mass_kg,
    )
    energy = defect * C_LIGHT * C_LIGHT
    return _finite_result(energy, "binding_energy")


def binding_energy_per_nucleon(
    proton_count: int,
    neutron_count: int,
    proton_mass_kg: float,
    neutron_mass_kg: float,
    nucleus_mass_kg: float,
) -> float:
    """Return signed binding energy per nucleon ``E / A`` [J], with ``A = Z+N > 0``."""
    z = _nucleon_count(proton_count, "proton_count")
    n = _nucleon_count(neutron_count, "neutron_count")
    nucleon_number = z + n
    if nucleon_number <= 0:
        raise ValueError("nucleon number A = Z+N must be positive")
    energy = binding_energy(
        z,
        n,
        proton_mass_kg,
        neutron_mass_kg,
        nucleus_mass_kg,
    )
    return _finite_result(energy / nucleon_number, "binding_energy_per_nucleon")


def mass_energy(mass_kg: float) -> float:
    """Return rest energy ``E = m c²`` [J]."""
    mass = _finite(mass_kg, "mass_kg", positive=True)
    return _finite_result(mass * C_LIGHT * C_LIGHT, "mass_energy")
