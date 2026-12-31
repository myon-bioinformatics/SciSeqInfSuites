"""Closed-form membrane forces in a spherical dome shell.

Thin spherical shell, radius ``R``, thickness ``t``, polar angle ``phi``
from the crown.  Sign convention: membrane forces ``N`` are force per
unit length, tensile positive.

Self-weight (surface load ``q = rho * g * t`` per unit shell area)::

    N_phi   = -q R / (1 + cos phi)
    N_theta =  q R * (1 / (1 + cos phi) - cos phi)

so the meridional force is compressive everywhere and the hoop force
changes sign where ``cos phi = (sqrt(5) - 1) / 2`` (phi ~= 51.83 deg):
compressive near the crown, tensile below.  That tensile hoop zone is
what a buried chain / tension ring must restrain in a masonry dome.

Uniform pressure ``p`` (positive internal) adds ``p R / 2`` to both.

General formulas only: no site-specific (e.g. Brunelleschi) dimensions,
which need primary-source confirmation before use.  This is the SSIS
closed-form layer for github.io #1118; discrete ring stacking belongs
to FluidFullSpeedSimulation and octagonal geometry to Aoi.
"""

import math

from ssislib.vacuum_validation import _finite


def hoop_zero_angle_rad() -> float:
    """Polar angle where the self-weight hoop force changes sign."""
    return math.acos((math.sqrt(5.0) - 1.0) / 2.0)


def spherical_dome_membrane_state(
    phi_rad: float = 0.0,
    *,
    radius_m: float = 1.0,
    thickness_m: float = 0.05,
    density_kg_m3: float = 2000.0,
    gravity_m_s2: float = 9.80665,
    pressure_pa: float = 0.0,
) -> dict[str, float | str]:
    """Membrane forces/stresses at ``phi`` and the ring tension there.

    ``ring_tension_n`` is the tension a ring at this parallel must carry
    to balance the horizontal component of ``N_phi``:
    ``T = -N_phi * cos(phi) * R * sin(phi)`` (positive = tension needed,
    i.e. outward thrust from a compressive meridian).
    """
    phi = _finite(phi_rad, "phi_rad", nonnegative=True)
    if phi >= math.pi:
        raise ValueError("phi_rad must be < pi (membrane formulas singular at the south pole)")
    radius = _finite(radius_m, "radius_m", positive=True)
    thickness = _finite(thickness_m, "thickness_m", positive=True)
    density = _finite(density_kg_m3, "density_kg_m3", nonnegative=True)
    gravity = _finite(gravity_m_s2, "gravity_m_s2", nonnegative=True)
    pressure = _finite(pressure_pa, "pressure_pa")

    q = density * gravity * thickness  # N/m^2 of shell surface
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    n_phi = -q * radius / (1.0 + cos_phi) + pressure * radius / 2.0
    n_theta = q * radius * (1.0 / (1.0 + cos_phi) - cos_phi) + pressure * radius / 2.0
    return {
        "phi_rad": phi,
        "parallel_radius_m": radius * sin_phi,
        "surface_load_n_m2": q,
        "n_phi_n_per_m": n_phi,
        "n_theta_n_per_m": n_theta,
        "sigma_phi_pa": n_phi / thickness,
        "sigma_theta_pa": n_theta / thickness,
        "hoop_regime": "tensile" if n_theta > 0.0 else "compressive" if n_theta < 0.0 else "zero",
        "ring_tension_n": -n_phi * cos_phi * radius * sin_phi,
        "hoop_zero_angle_rad": hoop_zero_angle_rad(),
    }
