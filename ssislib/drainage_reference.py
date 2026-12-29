"""Independent constant-area tank drainage references, stdlib only.

Extracted from FluidFullSpeedSimulation at
7e6d29a3c159257451262d025bd87475bab24ed8.
Copyright (c) 2026 myon. SPDX-License-Identifier: MIT
See LICENSE.ffss-MIT. All lengths, areas, time and gravity are SI.
"""
import math

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2


def _number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} is outside the physical domain")
    return value


def poiseuille_head(h0, t, tau):
    """Head for dh/dt=-h/tau with a constant positive time constant.

    No inflow, constant tank area, and a linear laminar discharge law.
    """
    h0 = _number(h0, "h0")
    t = _number(t, "t")
    tau = _number(tau, "tau", positive=True)
    return h0 * math.exp(-t / tau)


def torricelli_empty_time(h0, tank_area, orifice_area, cd, g=STANDARD_GRAVITY_MPS2):
    """Empty time under dh/dt=-(Cd*a/A)*sqrt(2*g*h), with no inflow."""
    h0 = _number(h0, "h0")
    tank_area = _number(tank_area, "tank_area", positive=True)
    orifice_area = _number(orifice_area, "orifice_area", positive=True)
    cd = _number(cd, "cd", positive=True)
    g = _number(g, "g", positive=True)
    if h0 == 0:
        return 0.0
    # Separate the square roots to avoid squaring a length or forming 2*h0.
    area_ratio = (tank_area / orifice_area) / cd
    gravity_scale = math.sqrt(2.0) * math.sqrt(h0) / math.sqrt(g)
    duration = area_ratio * gravity_scale
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("empty time is not representable")
    return duration


def torricelli_head(h0, t, tank_area, orifice_area, cd, g=STANDARD_GRAVITY_MPS2):
    """Return h0*(1-t/T)^2 before T, and exactly zero at and after T."""
    h0 = _number(h0, "h0")
    t = _number(t, "t")
    duration = torricelli_empty_time(h0, tank_area, orifice_area, cd, g)
    if t >= duration:
        return 0.0
    # The remaining-time form reduces cancellation near the dry boundary.
    remaining = (duration - t) / duration
    return (h0 * remaining) * remaining
