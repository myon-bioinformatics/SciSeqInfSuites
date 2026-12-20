"""Independent uniformly charged sphere closed-form reference (stdlib only).

SI units: coulomb (C), metre (m), volt per metre (V/m), volt (V), joule (J).
Coulomb's constant is reused from ``coulomb_point_charge_reference``.

The point-charge field stays in ``coulomb_point_charge_reference``. Infinite
line and sheet fields stay in ``gauss_symmetry_reference``. The exam solver
``gauss_charged_sphere`` calls this module.

Sign conventions
----------------
- Sphere radius is positive. Radial coordinate is nonnegative.
- Relative permittivity is positive.
- Inside a uniform sphere, ``E = (k / ε_r) Q r / R³``.
- Outside, the field and potential match a point charge ``k Q / r²`` and
  ``k Q / r``, independent of the interior permittivity in this model.
- The interior potential keeps the existing exam formula, including the
  ``ε_r`` placement already used by ``gauss_charged_sphere``.
- Self-energy is ``(3/5) k Q² / (ε_r R)``.
"""

from __future__ import annotations

import math

from ssislib.coulomb_point_charge_reference import coulomb_constant
from ssislib.vacuum_validation import _finite

__all__ = ("uniform_sphere_electrostatics",)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def uniform_sphere_electrostatics(
    total_charge_c: float,
    sphere_radius_m: float,
    radial_r_m: float,
    relative_permittivity: float = 1.0,
) -> dict[str, float]:
    """Return radial field, potential, and self-energy of a uniform sphere."""
    charge = _finite(total_charge_c, "total_charge_c")
    radius = _finite(sphere_radius_m, "sphere_radius_m", positive=True)
    radial = _finite(radial_r_m, "radial_r_m", nonnegative=True)
    permittivity = _finite(relative_permittivity, "relative_permittivity", positive=True)
    coulomb = coulomb_constant()
    if radial <= radius:
        field = (coulomb / permittivity) * (charge * radial) / (radius ** 3)
        potential = (coulomb * charge / radius) * (
            1.0 + (1.0 / (2.0 * permittivity)) * (1.0 - (radial / radius) ** 2)
        )
    else:
        field = (coulomb * charge) / (radial * radial)
        potential = (coulomb * charge) / radial
    self_energy = (3.0 * coulomb * charge * charge) / (5.0 * permittivity * radius)
    return {
        "electric_field_v_m": _finite_result(field, "electric_field_v_m"),
        "potential_v": _finite_result(potential, "potential_v"),
        "self_energy_j": _finite_result(self_energy, "self_energy_j"),
    }
