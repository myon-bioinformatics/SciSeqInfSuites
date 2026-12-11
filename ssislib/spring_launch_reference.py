"""Independent analytic reference for a spring-launched projectile (stdlib only).

Computes closed-form launch speed, flight time, horizontal range, and optimal
launch angle for a mass launched from an inclined compressed spring under
uniform gravity. Coordinates/lengths are metres, mass kilograms, spring
stiffness N/m, time seconds, and gravity metres per second squared.

The functions do not run, fit, or validate a particular simulation engine.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite


def analytic_launch(
    theta_deg: float,
    *,
    mass_kg: float = 1.0,
    spring_k: float = 200.0,
    compression_m: float = 0.25,
    natural_length_m: float = 0.0,
    gravity: float = 9.80665,
) -> dict[str, float]:
    """Return closed-form projectile quantities for launch angle ``theta_deg``.

    ``theta_deg`` must lie strictly inside ``(0, 90)``. If the stored elastic
    energy is insufficient to lift the mass along the compressed spring
    distance ``compression_m * sin(theta)``, ``v0_mps``, ``flight_time_s``, and
    ``range_m`` are returned as ``0.0``.
    """
    angle = _finite(theta_deg, "theta_deg", positive=True)
    if angle >= 90.0:
        raise ValueError("theta_deg must be strictly between 0 and 90")
    mass = _finite(mass_kg, "mass_kg", positive=True)
    k = _finite(spring_k, "spring_k", positive=True)
    d = _finite(compression_m, "compression_m", positive=True)
    l0 = _finite(natural_length_m, "natural_length_m", nonnegative=True)
    g = _finite(gravity, "gravity", positive=True)

    theta = math.radians(angle)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    e0 = 0.5 * k * d * d
    v0_sq = (2.0 * e0) / mass - 2.0 * g * d * sin_t
    h0 = l0 * sin_t
    if v0_sq <= 0.0:
        return {
            "theta_deg": angle,
            "e0_j": e0,
            "v0_mps": 0.0,
            "flight_time_s": 0.0,
            "range_m": 0.0,
            "launch_height_m": h0,
        }
    v0 = math.sqrt(v0_sq)
    vx = v0 * cos_t
    vy = v0 * sin_t
    t_flight = (vy + math.sqrt(vy * vy + 2.0 * g * h0)) / g
    rng = vx * t_flight
    return {
        "theta_deg": angle,
        "e0_j": e0,
        "v0_mps": v0,
        "flight_time_s": t_flight,
        "range_m": rng,
        "launch_height_m": h0,
    }


def find_analytic_optimum(
    *,
    mass_kg: float = 1.0,
    spring_k: float = 200.0,
    compression_m: float = 0.25,
    natural_length_m: float = 0.0,
    gravity: float = 9.80665,
    tol_deg: float = 1e-10,
) -> dict[str, float]:
    """Find the maximizing launch angle via dR/dtheta = 0 bisection or golden-section search."""
    tol = _finite(tol_deg, "tol_deg", positive=True)
    if tol >= 1.0:
        raise ValueError("tol_deg must be smaller than 1.0")
    mass = _finite(mass_kg, "mass_kg", positive=True)
    k = _finite(spring_k, "spring_k", positive=True)
    d = _finite(compression_m, "compression_m", positive=True)
    l0 = _finite(natural_length_m, "natural_length_m", nonnegative=True)
    g = _finite(gravity, "gravity", positive=True)

    # Upper bound where v0^2 > 0: sin(theta) < k*d / (2*m*g)
    sin_limit = (k * d) / (2.0 * mass * g)
    upper_rad = math.pi * 0.5 if sin_limit >= 1.0 else math.asin(sin_limit)
    lo_deg = 1e-9
    hi_deg = max(lo_deg * 2.0, math.degrees(upper_rad) - 1e-9)

    if l0 == 0.0:
        # Analytic derivative dR/dtheta = -2*d*cos(t)*sin(2t) + 2*(h_eq - 2*d*sin(t))*cos(2t)
        h_eq = (k * d * d) / (mass * g)

        def dr_dtheta(deg: float) -> float:
            t = math.radians(deg)
            return -2.0 * d * math.cos(t) * math.sin(2.0 * t) + 2.0 * (h_eq - 2.0 * d * math.sin(t)) * math.cos(2.0 * t)

        a, b = lo_deg, min(hi_deg, 45.0)
        while b - a > tol:
            mid = 0.5 * (a + b)
            if dr_dtheta(mid) > 0.0:
                a = mid
            else:
                b = mid
        opt_deg = 0.5 * (a + b)
    else:
        # Unimodal golden-section search over (lo_deg, hi_deg)
        phi = (math.sqrt(5.0) - 1.0) * 0.5
        a, b = lo_deg, hi_deg
        c = b - phi * (b - a)
        d_pt = a + phi * (b - a)
        fc = analytic_launch(c, mass_kg=mass, spring_k=k, compression_m=d, natural_length_m=l0, gravity=g)["range_m"]
        fd = analytic_launch(d_pt, mass_kg=mass, spring_k=k, compression_m=d, natural_length_m=l0, gravity=g)["range_m"]
        while b - a > tol:
            if fc < fd:
                a = c
                c = d_pt
                fc = fd
                d_pt = a + phi * (b - a)
                fd = analytic_launch(d_pt, mass_kg=mass, spring_k=k, compression_m=d, natural_length_m=l0, gravity=g)["range_m"]
            else:
                b = d_pt
                d_pt = c
                fd = fc
                c = b - phi * (b - a)
                fc = analytic_launch(c, mass_kg=mass, spring_k=k, compression_m=d, natural_length_m=l0, gravity=g)["range_m"]
        opt_deg = 0.5 * (a + b)

    return analytic_launch(
        opt_deg,
        mass_kg=mass,
        spring_k=k,
        compression_m=d,
        natural_length_m=l0,
        gravity=g,
    )
