"""Inverse-square vs inverse-cube comparison table (github.io #1114).

The workshop overlays ``n = 2`` and ``n = 3`` central-force motion from
the same initial condition.  The pieces already live in SSIS --
``kepler_orbit_reference`` (bound ellipse), ``inverse_cube_orbit_reference``
(regime/outcome) and ``central_force_effective_potential_reference``
(turning radii) -- but no single reference states the contrast the
assembly needs: bound or not, periapsis/apoapsis or the single turning
radius, and whether a period exists at all.

``central_force_exponent_comparison`` returns that table for one initial
condition.  The same numeric ``k`` is used for both exponents, matching
the workshop convention; note ``k`` carries different units per exponent
(m^3/s^2 for ``n = 2``, m^4/s^2 for ``n = 3``), so this compares shapes
of motion, not one physical constant.

``central_force_closed_form_availability`` states where elementary
closed forms exist: ``r(theta)`` and exact turning radii only for
``n = 2`` and ``n = 3``; the effective potential itself is exact for
every ``n > 0``; other exponents belong to numerical integration
(FluidFullSpeedSimulation).  Nothing here approximates silently.
"""

import math

from ssislib.central_force_effective_potential_reference import (
    central_force_turning_points,
)
from ssislib.inverse_cube_orbit_reference import inverse_cube_orbit_outcome
from ssislib.vacuum_validation import _finite


def central_force_closed_form_availability(exponent: float = 2.0) -> dict[str, object]:
    """Which elementary closed forms exist for ``-k / r**exponent``."""
    n = _finite(exponent, "exponent", positive=True)
    elementary = n in (2.0, 3.0)
    return {
        "exponent": n,
        "effective_potential_exact": True,
        "r_of_theta_elementary": elementary,
        "turning_radii_elementary": elementary,
        "bound_orbit_possible": n < 3.0,
        "route": (
            "ssis_closed_form"
            if elementary
            else "numerical_integration_with_exact_effective_potential"
        ),
    }


def _inverse_square_row(k, r0, vr0, v_perp0, h):
    energy = 0.5 * (vr0 * vr0 + v_perp0 * v_perp0) - k / r0
    eccentricity = math.sqrt(max(0.0, 1.0 + 2.0 * energy * h * h / (k * k)))
    periapsis = (h * h / k) / (1.0 + eccentricity)
    bound = energy < 0.0
    semi_major = -k / (2.0 * energy) if bound else None
    return {
        "exponent": 2.0,
        "specific_energy_j_per_kg": energy,
        "bound": bound,
        "outcome": "bound_ellipse" if bound else "unbound_escape",
        "eccentricity": eccentricity,
        "semi_major_axis_m": semi_major,
        "r_periapsis_m": periapsis,
        "r_apoapsis_m": semi_major * (1.0 + eccentricity) if bound else None,
        "period_s": (
            2.0 * math.pi * math.sqrt(semi_major**3 / k) if bound else None
        ),
        "turning_radii_m": central_force_turning_points(
            exponent=2.0, h_m2_s=h, energy_j_per_kg=energy
        )["turning_radii_m"],
    }


def _inverse_cube_row(k, r0, vr0, v_perp0, h):
    outcome = inverse_cube_orbit_outcome(
        k_m4_s2=k, r0_m=r0, vr0_mps=vr0, v_perp0_mps=v_perp0
    )
    energy = outcome["specific_energy_j_per_kg"]
    return {
        "exponent": 3.0,
        "specific_energy_j_per_kg": energy,
        "bound": False,
        "outcome": outcome["outcome"],
        "regime": outcome["regime"],
        "eccentricity": None,
        "semi_major_axis_m": None,
        "r_periapsis_m": None,
        "r_apoapsis_m": None,
        "period_s": None,
        "theta_escape_rad": outcome["theta_escape_rad"],
        "turning_radii_m": central_force_turning_points(
            exponent=3.0, h_m2_s=h, energy_j_per_kg=energy
        )["turning_radii_m"],
    }


def central_force_exponent_comparison(
    *,
    k: float = 1.0,
    r0_m: float = 1.0,
    vr0_mps: float = 0.0,
    v_perp0_mps: float = 0.5,
) -> dict[str, object]:
    """Contrast ``n = 2`` and ``n = 3`` from one initial condition.

    Defaults are the workshop default (``r0 = 1``, ``vr0 = 0``,
    ``v_perp0 = 0.5``, ``k = 1``): the inverse-square row is a bound
    ellipse with periapsis ``1/7`` and apoapsis ``1``, while the
    inverse-cube row has the single turning radius ``1`` and spirals
    into the centre -- no bound orbit and no period.
    """
    kk = _finite(k, "k", positive=True)
    r0 = _finite(r0_m, "r0_m", positive=True)
    vr0 = _finite(vr0_mps, "vr0_mps")
    v_perp0 = _finite(v_perp0_mps, "v_perp0_mps", positive=True)
    h = r0 * v_perp0
    return {
        "initial": {
            "k": kk,
            "r0_m": r0,
            "vr0_mps": vr0,
            "v_perp0_mps": v_perp0,
            "specific_angular_momentum_m2_s": h,
            "k_units_note": "same numeric k; units differ per exponent",
        },
        "rows": [
            _inverse_square_row(kk, r0, vr0, v_perp0, h),
            _inverse_cube_row(kk, r0, vr0, v_perp0, h),
        ],
        "closed_form_availability": [
            central_force_closed_form_availability(2.0),
            central_force_closed_form_availability(3.0),
        ],
    }
