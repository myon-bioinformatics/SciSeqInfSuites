"""Independent Newtonian shear closed-form reference (stdlib only).

SI units: pascal second (Pa s), reciprocal second (s⁻¹), pascal (Pa).

Stokes settling and Poiseuille pipe flow stay in their own modules. This
module exposes Newton's viscosity law for a linear shear rate.

Sign conventions
----------------
- Dynamic viscosity ``η > 0``.
- Shear rate ``du/dy`` is signed.
- Shear stress ``τ = η du/dy`` carries the sign of the shear rate.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = ("newtonian_shear_stress",)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def newtonian_shear_stress(viscosity_pa_s: float, shear_rate_per_s: float) -> float:
    """Return Newtonian shear stress ``τ = η du/dy`` [Pa]."""
    viscosity = _finite(viscosity_pa_s, "viscosity_pa_s", positive=True)
    shear_rate = _finite(shear_rate_per_s, "shear_rate_per_s")
    return _finite_result(viscosity * shear_rate, "newtonian_shear_stress")
