"""Closed-form small-offset analytic reference for a damped MagSafe magnetic snap ring."""

import math

from ssislib.math_primitives import damped_second_order_state
from ssislib.vacuum_validation import _finite


def magsafe_linearized_state(
    time_s: float,
    *,
    mass_kg: float = 0.05,
    inertia_kg_m2: float = 2.0e-3,
    radial_strength: float = 1.0,
    angular_strength: float = 0.35,
    radial_scale_mm: float = 8.1,
    angular_scale_mm: float = 8.1,
    radial_damping: float = 0.05,
    angular_damping: float = 0.02,
    r0_mm: float = 2.0,
    vr0_mm_s: float = 0.0,
    theta0_rad: float = 0.1,
    omega0_rad_s: float = 0.0,
) -> dict[str, float | str]:
    """Return exact linearized MagSafe radial/rotational state, regimes, and energy balance.

    Linearizes U(r, Δθ) = -k_r exp(-r²/(2σ_r²)) - k_θ exp(-r²/(2σ_θ²)) cos(Δθ) around (0, 0):
      k_r_eff = k_r / σ_r² + k_θ / σ_θ²,   k_θ_eff = k_θ
    """
    t = _finite(time_s, "time_s", nonnegative=True)
    mass = _finite(mass_kg, "mass_kg", positive=True)
    inertia = _finite(inertia_kg_m2, "inertia_kg_m2", positive=True)
    k_r = _finite(radial_strength, "radial_strength", nonnegative=True)
    k_t = _finite(angular_strength, "angular_strength", nonnegative=True)
    sigma_r = _finite(radial_scale_mm, "radial_scale_mm", positive=True)
    sigma_t = _finite(angular_scale_mm, "angular_scale_mm", positive=True)
    c_r = _finite(radial_damping, "radial_damping", nonnegative=True)
    c_t = _finite(angular_damping, "angular_damping", nonnegative=True)
    r0 = _finite(r0_mm, "r0_mm")
    vr0 = _finite(vr0_mm_s, "vr0_mm_s")
    th0 = _finite(theta0_rad, "theta0_rad")
    w0 = _finite(omega0_rad_s, "omega0_rad_s")

    k_r_eff = (k_r / (sigma_r * sigma_r)) + (k_t / (sigma_t * sigma_t))
    k_t_eff = k_t
    omega_r = math.sqrt(k_r_eff / mass)
    gamma_r = c_r / (2.0 * mass)
    omega_theta = math.sqrt(k_t_eff / inertia)
    gamma_theta = c_t / (2.0 * inertia)

    r_mm, vr_mm_s, radial_regime = damped_second_order_state(r0, vr0, gamma_r, omega_r, t)
    theta_rad, omega_rad_s, angular_regime = damped_second_order_state(th0, w0, gamma_theta, omega_theta, t)

    ke = 0.5 * mass * vr_mm_s * vr_mm_s + 0.5 * inertia * omega_rad_s * omega_rad_s
    pe = 0.5 * k_r_eff * r_mm * r_mm + 0.5 * k_t_eff * theta_rad * theta_rad
    e0 = (
        0.5 * mass * vr0 * vr0
        + 0.5 * inertia * w0 * w0
        + 0.5 * k_r_eff * r0 * r0
        + 0.5 * k_t_eff * th0 * th0
    )
    dissipated = e0 - (ke + pe)
    residual = (ke + pe + dissipated) - e0

    return {
        "time_s": t,
        "radial_regime": radial_regime,
        "angular_regime": angular_regime,
        "omega_r_rad_s": omega_r,
        "omega_theta_rad_s": omega_theta,
        "r_mm": r_mm,
        "vr_mm_s": vr_mm_s,
        "theta_rad": theta_rad,
        "omega_rad_s": omega_rad_s,
        "kinetic_energy": ke,
        "potential_energy": pe,
        "dissipated_energy": dissipated,
        "energy_residual": residual,
    }
