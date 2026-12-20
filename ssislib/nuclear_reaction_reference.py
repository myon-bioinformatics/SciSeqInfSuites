"""Independent nuclear-reaction Q-value closed-form reference (stdlib only).

SI units: kilogram (kg), joule (J). The speed of light is reused from
``exam_science_common.C_LIGHT``.

Masses are caller inputs. This module ships no reaction table. Nuclear
mass-defect binding energy stays in ``ssislib/nuclear_binding_reference.py``
and is not recomputed here.

Sign conventions
----------------
- Each mass is a positive finite kilogram value.
- Initial and final mass lists are nonempty.
- Mass change ``Δm = m_initial − m_final`` is signed.
- Q-value ``Q = (m_initial − m_final) c²`` is signed with ``Δm``.
  An exoergic reaction with lighter products has ``Q > 0``. An endoergic
  reaction with heavier products has ``Q < 0``.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import C_LIGHT
from ssislib.vacuum_validation import _finite

__all__ = (
    "reaction_mass_change",
    "reaction_q_value",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _masses(values, name: str) -> tuple[float, ...]:
    if type(values) not in (list, tuple) or not values:
        raise ValueError(f"{name} must be a nonempty list or tuple")
    return tuple(
        _finite(value, f"{name}[{index}]", positive=True)
        for index, value in enumerate(values)
    )


def reaction_mass_change(initial_masses_kg, final_masses_kg) -> float:
    """Return signed mass change ``Δm = m_initial − m_final`` [kg]."""
    initial = math.fsum(_masses(initial_masses_kg, "initial_masses_kg"))
    final = math.fsum(_masses(final_masses_kg, "final_masses_kg"))
    return _finite_result(initial - final, "reaction_mass_change")


def reaction_q_value(initial_masses_kg, final_masses_kg) -> float:
    """Return signed Q-value ``Q = (m_initial − m_final) c²`` [J]."""
    mass_change = reaction_mass_change(initial_masses_kg, final_masses_kg)
    energy = mass_change * C_LIGHT * C_LIGHT
    return _finite_result(energy, "reaction_q_value")
