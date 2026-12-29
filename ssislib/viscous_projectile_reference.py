"""Closed-form analytic reference for projectile motion with linear viscous drag."""

import math

from ssislib.exam_science_common import EXAM_GRAVITY_MPS2
from ssislib.math_primitives import integrated_relaxation_square, integrated_relaxation_weights
from ssislib.vacuum_validation import _finite


def viscous_projectile_state(
    time_s: float,
    *,
    mass_kg: float = 1.0,
    drag_coeff: float = 0.2,
    g_mps2: float = EXAM_GRAVITY_MPS2,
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
    integrals = integrated_relaxation_weights(u)
    weights = (math.exp(-u), integrals[0])
    vertical = (vy0, -v_term)
    vx = vx0 * weights[0]
    x = vx0 * tau * integrals[0]
    vy = math.sumprod(vertical, weights)
    y = tau * math.sumprod(vertical, integrals)

    ke = 0.5 * m * (vx * vx + vy * vy)
    pe = m * g * y
    # b * integral(|v|**2 dt), with b * tau = m.
    drag_work = m * (integrated_relaxation_square(vx0, 0.0, u)
                     + integrated_relaxation_square(vy0, -v_term, u))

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
