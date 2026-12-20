"""Ideal area-and-lever transformer closed form (stdlib only).

An ideal lever with input arm a_in and output arm a_out, together with
input area A_in and output area A_out, converts pressure by

    p_out / p_in = (A_in / A_out) * (a_in / a_out)

The force identity is

    (p_out * A_out) * a_out = (p_in * A_in) * a_in

Equal arms leave the area ratio. Equal areas leave the arm ratio.
This is a static transformer. It is not a measured middle-ear gain,
not a cochlear place map, and not an animation. Aoi owns the identity
checks.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite

__all__ = (
    "ideal_area_lever_facts",
    "ideal_area_lever_pressure_ratio",
)


def ideal_area_lever_pressure_ratio(
    area_in,
    area_out,
    *,
    arm_in=1.0,
    arm_out=1.0,
) -> dict[str, float]:
    """Return the ideal pressure ratio of an area change followed by a lever."""
    a_in = _finite(area_in, "area_in", positive=True)
    a_out = _finite(area_out, "area_out", positive=True)
    lever_in = _finite(arm_in, "arm_in", positive=True)
    lever_out = _finite(arm_out, "arm_out", positive=True)
    area_ratio = a_in / a_out
    arm_ratio = lever_in / lever_out
    return {
        "area_in": a_in,
        "area_out": a_out,
        "arm_in": lever_in,
        "arm_out": lever_out,
        "area_ratio": area_ratio,
        "arm_ratio": arm_ratio,
        "pressure_ratio": area_ratio * arm_ratio,
    }


def ideal_area_lever_facts() -> dict[str, str | bool]:
    """Return labels for the ideal area-and-lever pressure ratio."""
    return {
        "kind": "ideal-area-lever",
        "pressure_ratio": "p_out / p_in = (A_in / A_out) * (a_in / a_out)",
        "moment_identity": "(p_out A_out) a_out = (p_in A_in) a_in",
        "aoi_owns_identity_checks": True,
        "ssis_exposes_closed_form": True,
    }
