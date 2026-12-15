"""Closed-form normal-mode superposition reference for two coupled symmetric oscillators."""

import math

from ssislib.math_primitives import harmonic_state
from ssislib.vacuum_validation import _finite


def coupled_modes_state(
    time_s: float,
    *,
    mass_kg: float = 1.0,
    wall_k: float = 16.0,
    coupling_k: float = 1.0,
    x1_0_m: float = 1.0,
    x2_0_m: float = 0.0,
    v1_0_mps: float = 0.0,
    v2_0_mps: float = 0.0,
) -> dict[str, float]:
    """Return exact modal frequencies, beat period, and displacements/velocities at time_s."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    kw = _finite(wall_k, "wall_k", positive=True)
    kc = _finite(coupling_k, "coupling_k", nonnegative=True)
    x1_0 = _finite(x1_0_m, "x1_0_m")
    x2_0 = _finite(x2_0_m, "x2_0_m")
    v1_0 = _finite(v1_0_mps, "v1_0_mps")
    v2_0 = _finite(v2_0_mps, "v2_0_mps")

    omega_sym = math.sqrt(kw / m)
    omega_anti = math.sqrt((kw + 2.0 * kc) / m)
    beat_period = (math.pi * m * (omega_anti + omega_sym)) / kc if kc > 0.0 else math.inf

    q_sym_0 = 0.5 * (x1_0 + x2_0)
    dq_sym_0 = 0.5 * (v1_0 + v2_0)
    q_anti_0 = 0.5 * (x1_0 - x2_0)
    dq_anti_0 = 0.5 * (v1_0 - v2_0)

    q_sym, dq_sym = harmonic_state(q_sym_0, dq_sym_0, omega_sym, t)
    q_anti, dq_anti = harmonic_state(q_anti_0, dq_anti_0, omega_anti, t)

    x1 = q_sym + q_anti
    x2 = q_sym - q_anti
    v1 = dq_sym + dq_anti
    v2 = dq_sym - dq_anti

    total_e = (
        0.5 * m * (v1 * v1 + v2 * v2)
        + 0.5 * kw * (x1 * x1 + x2 * x2)
        + 0.5 * kc * ((x1 - x2) ** 2)
    )

    return {
        "time_s": t,
        "omega_sym_rad_s": omega_sym,
        "omega_anti_rad_s": omega_anti,
        "beat_period_s": beat_period,
        "x1_m": x1,
        "x2_m": x2,
        "v1_mps": v1,
        "v2_mps": v2,
        "total_energy_j": total_e,
    }
