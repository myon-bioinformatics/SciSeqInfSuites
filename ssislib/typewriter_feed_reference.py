"""Typewriter tile feed closed forms (stdlib only).

A tile falls from rest through a vertical drop under constant gravity.
The drop time and landing speed reuse ``kinematics_reference``. After the
key is released, a rubber band of stiffness ``k`` stretched by ``x``
pushes the tile. Force and elastic energy reuse ``hooke_law_reference``.

The video prints neither the drop nor the stiffness. The defaults below
are a model, not a measurement. The quarter turn and the board advance
are geometric identities in Aoi. The discrete feed is in
FluidFullSpeedSimulation.

Sign conventions
----------------
- Drop ``h > 0`` is downward. Landing speed is positive downward.
- Rubber-band stretch ``x`` uses the Hooke convention: the restoring
  force is ``−k x``.
"""

from __future__ import annotations

from ssislib.archimedes_buoyancy_reference import STANDARD_GRAVITY_MPS2
from ssislib.hooke_law_reference import hooke_elastic_energy, hooke_force
from ssislib.kinematics_reference import (
    constant_acceleration_velocity,
    rest_drop_time,
)
from ssislib.vacuum_validation import _finite

__all__ = ("typewriter_feed_reference",)

DEFAULT_DROP_M = 0.08
DEFAULT_STRETCH_M = 0.02
DEFAULT_STIFFNESS_N_PER_M = 40.0


def typewriter_feed_reference(
    *,
    drop_m: float = DEFAULT_DROP_M,
    stretch_m: float = DEFAULT_STRETCH_M,
    stiffness_n_per_m: float = DEFAULT_STIFFNESS_N_PER_M,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Return the model drop time, landing speed, and rubber-band push."""
    drop = _finite(drop_m, "drop_m", positive=True)
    stretch = _finite(stretch_m, "stretch_m")
    stiffness = _finite(stiffness_n_per_m, "stiffness_n_per_m", positive=True)
    gravity = _finite(gravity_mps2, "gravity_mps2", positive=True)
    time_s = rest_drop_time(drop, gravity)
    landing = constant_acceleration_velocity(0.0, gravity, time_s)
    return {
        "drop_m": drop,
        "drop_time_s": time_s,
        "landing_speed_mps": landing,
        "rubber_force_n": hooke_force(stiffness, stretch),
        "rubber_energy_j": hooke_elastic_energy(stiffness, stretch),
    }
