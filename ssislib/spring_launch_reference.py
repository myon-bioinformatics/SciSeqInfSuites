"""Independent analytic reference for a spring-launched projectile (stdlib only).

Computes closed-form launch speed, flight time, horizontal range, and optimal
launch angle for a mass launched from an inclined compressed spring under
uniform gravity. Coordinates/lengths are metres, mass kilograms, spring
stiffness N/m, time seconds, and gravity metres per second squared.

The functions do not run, fit, or validate a particular simulation engine.
"""

from __future__ import annotations

import math


def _finite(value: object, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite real number")
    try:
        out = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite real number")
    if (positive and out <= 0.0) or (nonnegative and out < 0.0):
        raise ValueError(f"{name} is out of range")
    return out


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
    step_deg: float = 0.05,
) -> dict[str, float]:
    """Grid-search the maximizing launch angle over ``(0, 90)`` degrees."""
    step = _finite(step_deg, "step_deg", positive=True)
    if step >= 45.0:
        raise ValueError("step_deg must be smaller than 45")
    best: dict[str, float] | None = None
    n = int(math.floor(90.0 / step))
    for i in range(1, n):
        deg = i * step
        if deg >= 90.0:
            break
        res = analytic_launch(
            deg,
            mass_kg=mass_kg,
            spring_k=spring_k,
            compression_m=compression_m,
            natural_length_m=natural_length_m,
            gravity=gravity,
        )
        if best is None or res["range_m"] > best["range_m"]:
            best = res
    assert best is not None
    return best
