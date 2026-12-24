"""Geocentric two-circle closed forms for a circular Mars (stdlib only).

On coplanar circular orbits the heliocentric positions of Earth and Mars
are each one uniform circular motion. The geocentric position of Mars is
their difference, so the apparent path is the sum of two circles. That is
the closed form behind the two-circle account of retrograde motion.

Circular speed stays in ``circular_orbit_speed``. The sidereal period
stays in ``kepler_orbit_elements``, evaluated at that circular speed.
This module does not recompute either formula. Fourier reconstruction of
an arbitrary closed orbit stays in Aoi. Discrete samples stay in
FluidFullSpeedSimulation.

The defaults are a circular model, not an ephemeris. Solar mass and the
astronomical unit are the same literals used by the existing solar tests.

Sign conventions
----------------
- Radii and the central mass are positive, and Mars lies outside Earth.
- Longitude grows with the orbital sense. Retrograde means a negative
  geocentric longitude rate.
- Time may be any finite number of seconds. Phase zero puts both planets
  on the positive x-axis, which is opposition in this model.
"""

from __future__ import annotations

import math

from ssislib.exam_science_common import G_GRAV
from ssislib.kepler_orbit_reference import kepler_orbit_elements
from ssislib.orbital_speed_reference import circular_orbit_speed
from ssislib.vacuum_validation import _finite

__all__ = (
    "ASTRONOMICAL_UNIT_M",
    "MARS_ORBIT_RADIUS_M",
    "SOLAR_MASS_KG",
    "circular_planet_state",
    "geocentric_mars_reference",
    "sidereal_period_s",
)

ASTRONOMICAL_UNIT_M = 1.495978707e11
SOLAR_MASS_KG = 1.98847e30
MARS_ORBIT_RADIUS_M = 1.523679 * ASTRONOMICAL_UNIT_M


def sidereal_period_s(
    radius_m: float,
    *,
    central_mass_kg: float = SOLAR_MASS_KG,
) -> float:
    """Return the circular Kepler period at ``radius_m``."""
    radius = _finite(radius_m, "radius_m", positive=True)
    mass = _finite(central_mass_kg, "central_mass_kg", positive=True)
    speed = circular_orbit_speed(mass, radius)
    elements = kepler_orbit_elements(
        mu_m3_s2=G_GRAV * mass,
        r0_m=radius,
        v_perp0_mps=speed,
    )
    return elements["period_s"]


def circular_planet_state(
    radius_m: float,
    time_s: float,
    *,
    phase_rad: float = 0.0,
    central_mass_kg: float = SOLAR_MASS_KG,
) -> dict[str, float]:
    """Return heliocentric position and velocity on a circular orbit."""
    radius = _finite(radius_m, "radius_m", positive=True)
    time = _finite(time_s, "time_s")
    phase = _finite(phase_rad, "phase_rad")
    mass = _finite(central_mass_kg, "central_mass_kg", positive=True)
    period = sidereal_period_s(radius, central_mass_kg=mass)
    speed = circular_orbit_speed(mass, radius)
    omega = 2.0 * math.pi / period
    angle = phase + omega * time
    return {
        "period_s": period,
        "speed_mps": speed,
        "x_m": radius * math.cos(angle),
        "y_m": radius * math.sin(angle),
        "vx_mps": -speed * math.sin(angle),
        "vy_mps": speed * math.cos(angle),
    }


def geocentric_mars_reference(
    time_s: float = 0.0,
    *,
    earth_radius_m: float = ASTRONOMICAL_UNIT_M,
    mars_radius_m: float = MARS_ORBIT_RADIUS_M,
    earth_phase_rad: float = 0.0,
    mars_phase_rad: float = 0.0,
    central_mass_kg: float = SOLAR_MASS_KG,
) -> dict[str, float]:
    """Return the two-circle geocentric state of circular Mars."""
    earth_radius = _finite(earth_radius_m, "earth_radius_m", positive=True)
    mars_radius = _finite(mars_radius_m, "mars_radius_m", positive=True)
    if mars_radius <= earth_radius:
        raise ValueError("mars_radius_m must exceed earth_radius_m")
    time = _finite(time_s, "time_s")
    earth = circular_planet_state(
        earth_radius,
        time,
        phase_rad=earth_phase_rad,
        central_mass_kg=central_mass_kg,
    )
    mars = circular_planet_state(
        mars_radius,
        time,
        phase_rad=mars_phase_rad,
        central_mass_kg=central_mass_kg,
    )
    dx = mars["x_m"] - earth["x_m"]
    dy = mars["y_m"] - earth["y_m"]
    dvx = mars["vx_mps"] - earth["vx_mps"]
    dvy = mars["vy_mps"] - earth["vy_mps"]
    separation = math.hypot(dx, dy)
    if separation == 0.0:
        raise ValueError("geocentric separation vanished")
    longitude = math.atan2(dy, dx)
    longitude_rate = (dx * dvy - dy * dvx) / (separation * separation)
    synodic = 1.0 / abs(1.0 / earth["period_s"] - 1.0 / mars["period_s"])
    return {
        "earth_period_s": earth["period_s"],
        "mars_period_s": mars["period_s"],
        "synodic_period_s": synodic,
        "separation_m": separation,
        "longitude_rad": longitude,
        "longitude_rate_rad_s": longitude_rate,
        "retrograde": 1.0 if longitude_rate < 0.0 else 0.0,
        "x_m": dx,
        "y_m": dy,
    }
