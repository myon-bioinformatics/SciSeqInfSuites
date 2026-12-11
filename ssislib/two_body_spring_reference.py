"""Independent analytic reference for two-body coupled spring oscillation (stdlib only).

Splits motion into conserved center-of-mass velocity v_cm and relative simple
harmonic motion with reduced mass mu = m1*m2/(m1+m2) and omega = sqrt(k/mu).
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite


def two_body_spring_state(
    time_s: float,
    *,
    m1_kg: float = 1.0,
    m2_kg: float = 2.0,
    spring_k: float = 18.0,
    x1_0_m: float = 0.0,
    x2_0_m: float = 1.2,
    natural_length_m: float = 1.0,
    v1_0_mps: float = 3.0,
    v2_0_mps: float = 0.0,
) -> dict[str, float]:
    """Return closed-form positions, velocities, extension, and max extension at ``time_s``."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m1 = _finite(m1_kg, "m1_kg", positive=True)
    m2 = _finite(m2_kg, "m2_kg", positive=True)
    k = _finite(spring_k, "spring_k", positive=True)
    x1_0 = _finite(x1_0_m, "x1_0_m")
    x2_0 = _finite(x2_0_m, "x2_0_m")
    l0 = _finite(natural_length_m, "natural_length_m", nonnegative=True)
    v1_0 = _finite(v1_0_mps, "v1_0_mps")
    v2_0 = _finite(v2_0_mps, "v2_0_mps")

    total_m = m1 + m2
    mu = (m1 * m2) / total_m
    omega = math.sqrt(k / mu)

    x_cm_0 = (m1 * x1_0 + m2 * x2_0) / total_m
    v_cm = (m1 * v1_0 + m2 * v2_0) / total_m
    x_cm = x_cm_0 + v_cm * t

    xi_0 = (x2_0 - x1_0) - l0
    v_rel_0 = v2_0 - v1_0

    cos_wt = math.cos(omega * t)
    sin_wt = math.sin(omega * t)
    xi = xi_0 * cos_wt + (v_rel_0 / omega) * sin_wt
    v_rel = -xi_0 * omega * sin_wt + v_rel_0 * cos_wt

    sep = l0 + xi
    x1 = x_cm - (m2 / total_m) * sep
    x2 = x_cm + (m1 / total_m) * sep
    v1 = v_cm - (m2 / total_m) * v_rel
    v2 = v_cm + (m1 / total_m) * v_rel

    max_ext = math.hypot(xi_0, v_rel_0 / omega)
    total_energy = 0.5 * total_m * v_cm * v_cm + 0.5 * k * max_ext * max_ext
    return {
        "time_s": t,
        "x1_m": x1,
        "x2_m": x2,
        "v1_mps": v1,
        "v2_mps": v2,
        "v_cm_mps": v_cm,
        "extension_m": xi,
        "max_extension_m": max_ext,
        "omega_rad_s": omega,
        "total_energy_j": total_energy,
    }
