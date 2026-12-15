"""Closed-form collision-count reference for elastic 2-body + rigid wall collisions."""

import math

from ssislib.vacuum_validation import _finite


def elastic_wall_collisions_count(
    *,
    big_mass_kg: float = 100.0,
    small_mass_kg: float = 1.0,
    v0_mps: float = 1.0,
) -> dict[str, float | int]:
    """Return exact collision count (Galperin pi-billiards) and initial kinetic energy."""
    m_big = _finite(big_mass_kg, "big_mass_kg", positive=True)
    m_small = _finite(small_mass_kg, "small_mass_kg", positive=True)
    v0 = _finite(v0_mps, "v0_mps", positive=True)

    theta = math.atan2(math.sqrt(m_small), math.sqrt(m_big))
    ratio = math.pi / theta
    if abs(ratio - round(ratio)) < 1e-12:
        count = int(round(ratio)) - 1
    else:
        count = int(math.floor(ratio))

    return {
        "phase_angle_rad": theta,
        "collision_count": count,
        "kinetic_energy_j": 0.5 * m_big * v0 * v0,
    }
