"""Closed-form reference for inverse-cube central-force motion.

Attractive acceleration ``-k / r**3`` (``k > 0``, units m^4/s^2) with
specific angular momentum ``h = r**2 * theta_dot`` gives, for ``u = 1/r``,
the Binet equation ``u'' + (1 - k/h**2) * u = 0``.  The regime is therefore
set by ``h**2`` versus ``k`` (not by the sign of the energy alone):

- ``h**2 > k``: trigonometric ``u(theta)``; ``u`` reaches zero at finite
  ``theta``, so the particle escapes to ``r -> inf``.  No bound orbit.
- ``h**2 < k``: hyperbolic ``u(theta)``; generically ``u`` grows
  exponentially and the particle spirals into the centre, except for the
  measure-zero decaying branch and coefficient signs that cross ``u = 0``
  (escape).
- ``h**2 == k``: ``u`` is linear in ``theta`` (spiral in/out, or the
  unstable circular orbit when the slope is zero).

This is the closed-form counterpart of the inverse-square Kepler case in
``kepler_orbit_reference``: unlike ``n = 2`` there is no bound elliptical
orbit and no period for ``n = 3``.  General ``n`` has no elementary
``r(theta)`` except ``n = 2`` and ``n = 3`` (Bertrand's theorem covers the
bound-orbit side); other exponents belong to numerical integration.
"""

import math

from ssislib.vacuum_validation import _finite

_REL_TOL = 1e-12


def _initial(k_m4_s2, r0_m, vr0_mps, v_perp0_mps):
    k = _finite(k_m4_s2, "k_m4_s2", positive=True)
    r0 = _finite(r0_m, "r0_m", positive=True)
    vr0 = _finite(vr0_mps, "vr0_mps")
    v_perp0 = _finite(v_perp0_mps, "v_perp0_mps", positive=True)
    h = r0 * v_perp0
    u0 = 1.0 / r0
    du0 = -vr0 / h
    energy = 0.5 * (vr0 * vr0 + v_perp0 * v_perp0) - k / (2.0 * r0 * r0)
    return k, r0, vr0, v_perp0, h, u0, du0, energy


def _regime(k, h):
    ratio = k / (h * h)
    if abs(ratio - 1.0) <= _REL_TOL:
        return "critical", 0.0
    if ratio < 1.0:
        return "trigonometric", math.sqrt(1.0 - ratio)
    return "hyperbolic", math.sqrt(ratio - 1.0)


def _u_and_du(theta, regime, rate, u0, du0):
    if regime == "critical":
        return u0 + du0 * theta, du0
    if regime == "trigonometric":
        c, s = math.cos(rate * theta), math.sin(rate * theta)
        return u0 * c + (du0 / rate) * s, -u0 * rate * s + du0 * c
    c, s = math.cosh(rate * theta), math.sinh(rate * theta)
    return u0 * c + (du0 / rate) * s, u0 * rate * s + du0 * c


def inverse_cube_orbit_state(
    theta_rad: float = 0.0,
    *,
    k_m4_s2: float = 1.0,
    r0_m: float = 1.0,
    vr0_mps: float = 0.0,
    v_perp0_mps: float = 1.2,
) -> dict[str, float | str]:
    """Return ``r(theta)`` and conserved quantities at polar angle ``theta``.

    ``theta_rad`` is measured from the initial position and must be
    nonnegative (``v_perp0_mps > 0`` makes ``theta`` increase with time).
    Raises ``ValueError`` once the closed form reaches ``u <= 0``, i.e.
    past escape to ``r -> inf``.
    """
    theta = _finite(theta_rad, "theta_rad", nonnegative=True)
    k, _r0, _vr0, _vp0, h, u0, du0, energy = _initial(
        k_m4_s2, r0_m, vr0_mps, v_perp0_mps
    )
    regime, rate = _regime(k, h)
    u, du = _u_and_du(theta, regime, rate, u0, du0)
    if u <= 0.0:
        raise ValueError("orbit has escaped (u <= 0); r(theta) is not finite there")
    return {
        "regime": regime,
        "rate_per_rad": rate,
        "r_m": 1.0 / u,
        "u_per_m": u,
        "du_dtheta_per_m": du,
        "vr_mps": -h * du,
        "specific_energy_j_per_kg": energy,
        "specific_angular_momentum_m2_s": h,
    }


def inverse_cube_orbit_outcome(
    *,
    k_m4_s2: float = 1.0,
    r0_m: float = 1.0,
    vr0_mps: float = 0.0,
    v_perp0_mps: float = 1.2,
) -> dict[str, float | str | None]:
    """Classify the future orbit: escape, spiral fall, or unstable circle.

    ``theta_escape_rad`` is the finite angle where ``u`` crosses zero when
    the particle escapes that way, else ``None`` (asymptotic escape on the
    decaying hyperbolic branch, spiral fall, or the circular case).
    ``r_turning_m`` is the radius where ``vr = 0`` ahead of the start, when
    one exists with ``u > 0``, else ``None``.
    """
    k, _r0, _vr0, _vp0, h, u0, du0, energy = _initial(
        k_m4_s2, r0_m, vr0_mps, v_perp0_mps
    )
    regime, rate = _regime(k, h)
    theta_escape: float | None = None
    r_turning: float | None = None

    if regime == "critical":
        if du0 > 0.0:
            outcome = "spiral_fall"
        elif du0 < 0.0:
            outcome = "escape"
            theta_escape = -u0 / du0
        else:
            outcome = "unstable_circular"
            r_turning = 1.0 / u0
    elif regime == "trigonometric":
        outcome = "escape"
        # u = A cos(rate*theta - phi); first zero ahead of theta = 0.
        phi = math.atan2(du0 / rate, u0)
        theta_escape = (phi + math.pi / 2.0) / rate
        theta_turn = phi / rate
        if theta_turn > 0.0:
            u_turn, _ = _u_and_du(theta_turn, regime, rate, u0, du0)
            if u_turn > 0.0:
                r_turning = 1.0 / u_turn
    else:
        grow = 0.5 * (u0 + du0 / rate)
        if grow > 0.0:
            outcome = "spiral_fall"
        elif grow < 0.0:
            outcome = "escape"
            theta_escape = math.atanh(-u0 * rate / du0) / rate
        else:
            outcome = "escape"  # decaying branch: u -> 0 as theta -> inf
        if du0 != 0.0:
            ratio = -du0 / (u0 * rate)
            if abs(ratio) < 1.0:
                theta_turn = math.atanh(ratio) / rate
                if theta_turn > 0.0:
                    u_turn, _ = _u_and_du(theta_turn, regime, rate, u0, du0)
                    if u_turn > 0.0:
                        r_turning = 1.0 / u_turn

    return {
        "regime": regime,
        "outcome": outcome,
        "rate_per_rad": rate,
        "theta_escape_rad": theta_escape,
        "r_turning_m": r_turning,
        "specific_energy_j_per_kg": energy,
        "specific_angular_momentum_m2_s": h,
        "bound_orbit_possible": "no",
    }
