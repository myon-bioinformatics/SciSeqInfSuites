"""Closed-form analytic reference for projectile motion with linear viscous drag."""

import math

from ssislib.math_primitives import exp1_ramp
from ssislib.vacuum_validation import _finite


def viscous_projectile_state(
    time_s: float,
    *,
    mass_kg: float = 1.0,
    drag_coeff: float = 0.2,
    g_mps2: float = 9.8,
    vx0_mps: float = 10.0,
    vy0_mps: float = 12.0,
) -> dict[str, float]:
    """Return exact position, velocity, terminal speed, and energies under F_drag = -b * v."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    b = _finite(drag_coeff, "drag_coeff", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)
    vx0 = _finite(vx0_mps, "vx0_mps")
    vy0 = _finite(vy0_mps, "vy0_mps")

    tau = m / b
    v_term = m * g / b
    u = t / tau
    exp_t = math.exp(-u)
    one_minus_exp = -math.expm1(-u)

    vx = vx0 * exp_t
    x = vx0 * tau * one_minus_exp
    vy = (vy0 + v_term) * exp_t - v_term
    y = vy0 * tau * one_minus_exp - v_term * tau * exp1_ramp(u)

    ke = 0.5 * m * (vx * vx + vy * vy)
    pe = m * g * y
    e0 = 0.5 * m * (vx0 * vx0 + vy0 * vy0)
    drag_work = e0 - (ke + pe)

    return {
        "time_s": t,
        "tau_s": tau,
        "v_terminal_mps": v_term,
        "x_m": x,
        "y_m": y,
        "vx_mps": vx,
        "vy_mps": vy,
        "kinetic_energy_j": ke,
        "potential_energy_j": pe,
        "drag_dissipated_j": drag_work,
    }
