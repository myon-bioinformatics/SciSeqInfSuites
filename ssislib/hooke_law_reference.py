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

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "hooke_elastic_energy",
    "hooke_force",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def hooke_force(spring_k: float, displacement_m: float) -> float:
    """Return the signed restoring force ``F = −k x`` [N]."""
    stiffness = _finite(spring_k, "spring_k", positive=True)
    displacement = _finite(displacement_m, "displacement_m")
    return _finite_result(-stiffness * displacement, "hooke_force")


def hooke_elastic_energy(spring_k: float, displacement_m: float) -> float:
    """Return the elastic energy ``U = (1/2) k x²`` [J]."""
    stiffness = _finite(spring_k, "spring_k", positive=True)
    displacement = _finite(displacement_m, "displacement_m")
    energy = 0.5 * stiffness * displacement * displacement
    return _finite_result(energy, "hooke_elastic_energy")
