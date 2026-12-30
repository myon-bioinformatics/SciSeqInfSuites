"""Independent Hooke's-law closed-form reference (stdlib only).

SI units: newton per metre (N/m), metre (m), newton (N), joule (J).

The simple-harmonic Hamiltonian and ``ω = sqrt(k/m)`` stay in
``ssislib/hamiltonian_mechanics_reference.py``. This module does not
recompute those quantities.

Sign conventions
----------------
- Displacement ``x`` is signed. Positive ``x`` is stretch of a spring whose
  unstretched length is the origin.
- Restoring force ``F = −k x`` with ``k > 0``. A positive stretch produces a
  negative (restoring) force.
- Elastic energy ``U = (1/2) k x²`` is nonnegative.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite

__all__ = (
    "hooke_elastic_energy",
    "hooke_force",
)


def hooke_force(stiffness_newtons_per_meter: float, displacement_meters: float) -> float:
    """Return the signed restoring force ``F = −k x`` [N]."""
    stiffness = _finite(stiffness_newtons_per_meter, "stiffness_newtons_per_meter", positive=True)
    displacement = _finite(displacement_meters, "displacement_meters")
    return _finite(-stiffness * displacement, "hooke_force")


def hooke_elastic_energy(stiffness_newtons_per_meter: float, displacement_meters: float) -> float:
    """Return the elastic energy ``U = (1/2) k x²`` [J]."""
    stiffness = _finite(stiffness_newtons_per_meter, "stiffness_newtons_per_meter", positive=True)
    displacement = _finite(displacement_meters, "displacement_meters")
    energy = 0.5 * stiffness * displacement * displacement
    return _finite(energy, "hooke_elastic_energy")
