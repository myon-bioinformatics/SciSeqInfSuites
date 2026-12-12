"""Closed-form analytic reference for a damped rotational torsion pendulum."""

import math

from ssislib.vacuum_validation import _finite


def torsion_pendulum_state(
    time_s: float,
    *,
    inertia_kg_m2: float = 0.05,
    torsion_k_nm_per_rad: float = 0.2,
    damping_c: float = 0.02,
    theta0_rad: float = 0.5,
    omega0_rad_s: float = 0.0,
) -> dict[str, float | str]:
    """Return exact angle, angular velocity, regime, and energy balance at time_s."""
    t = _finite(time_s, "time_s", nonnegative=True)
    i_rot = _finite(inertia_kg_m2, "inertia_kg_m2", positive=True)
    kappa = _finite(torsion_k_nm_per_rad, "torsion_k_nm_per_rad", positive=True)
    c = _finite(damping_c, "damping_c", nonnegative=True)
    th0 = _finite(theta0_rad, "theta0_rad")
    w0 = _finite(omega0_rad_s, "omega0_rad_s")

    gamma = c / (2.0 * i_rot)
    omega_nat = math.sqrt(kappa / i_rot)
    disc = gamma * gamma - omega_nat * omega_nat

    if disc < -1e-12:
        regime = "underdamped"
        omega_d = math.sqrt(-disc)
        b_coef = (w0 + gamma * th0) / omega_d
        exp_t = math.exp(-gamma * t)
        cos_t = math.cos(omega_d * t)
        sin_t = math.sin(omega_d * t)
        theta = exp_t * (th0 * cos_t + b_coef * sin_t)
        omega = exp_t * (
            (-gamma * th0 + omega_d * b_coef) * cos_t
            + (-gamma * b_coef - omega_d * th0) * sin_t
        )
    elif abs(disc) <= 1e-12:
        regime = "critically_damped"
        b_coef = w0 + gamma * th0
        exp_t = math.exp(-gamma * t)
        theta = exp_t * (th0 + b_coef * t)
        omega = exp_t * (b_coef - gamma * (th0 + b_coef * t))
    else:
        regime = "overdamped"
        s_diff = math.sqrt(disc)
        s1 = -gamma + s_diff
        s2 = -gamma - s_diff
        c1 = (w0 - s2 * th0) / (s1 - s2)
        c2 = th0 - c1
        e1 = math.exp(s1 * t)
        e2 = math.exp(s2 * t)
        theta = c1 * e1 + c2 * e2
        omega = c1 * s1 * e1 + c2 * s2 * e2

    ke_rot = 0.5 * i_rot * omega * omega
    pe_tor = 0.5 * kappa * theta * theta
    e0 = 0.5 * i_rot * w0 * w0 + 0.5 * kappa * th0 * th0
    dissipated = e0 - (ke_rot + pe_tor)

    return {
        "time_s": t,
        "regime": regime,
        "omega_natural_rad_s": omega_nat,
        "theta_rad": theta,
        "omega_rad_s": omega,
        "rotational_ke_j": ke_rot,
        "torsional_pe_j": pe_tor,
        "dissipated_energy_j": dissipated,
    }
