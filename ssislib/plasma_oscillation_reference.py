"""Closed-form Langmuir electron plasma oscillation frequency and Debye length reference."""

import math

from ssislib.exam_science_common import E_CHARGE, K_BOLTZMANN
from ssislib.math_primitives import harmonic_state
from ssislib.vacuum_validation import _finite

EPSILON_0 = 8.8541878128e-12
M_ELECTRON = 9.1093837015e-31


def plasma_frequency_state(
    time_s: float,
    *,
    electron_density_m3: float = 1.0e16,
    electron_temp_k: float = 1.0e4,
    x0_m: float = 1.0e-4,
) -> dict[str, float]:
    """Return plasma frequency omega_p, Debye length, and harmonic displacement x(t)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    n_e = _finite(electron_density_m3, "electron_density_m3", positive=True)
    temp = _finite(electron_temp_k, "electron_temp_k", positive=True)
    x0 = _finite(x0_m, "x0_m")

    omega_p = math.sqrt((n_e * E_CHARGE * E_CHARGE) / (EPSILON_0 * M_ELECTRON))
    debye_m = math.sqrt((EPSILON_0 * K_BOLTZMANN * temp) / (n_e * E_CHARGE * E_CHARGE))
    x_t, v_t = harmonic_state(x0, 0.0, omega_p, t)

    return {
        "time_s": t,
        "plasma_omega_rad_s": omega_p,
        "debye_length_m": debye_m,
        "displacement_m": x_t,
        "velocity_mps": v_t,
    }
