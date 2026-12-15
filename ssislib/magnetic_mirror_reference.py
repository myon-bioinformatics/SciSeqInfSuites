"""Closed-form adiabatic magnetic-mirror turning point reference."""

import math

from ssislib.vacuum_validation import _finite


def magnetic_mirror_turning_point(
    *,
    mass_kg: float = 1.0e-26,
    b0_tesla: float = 1.0,
    gradient_alpha_per_m2: float = 4.0,
    pitch_angle_deg: float = 30.0,
    energy_j: float = 1.0e-15,
) -> dict[str, float]:
    """Return magnetic moment mu, turning point z_turn, and axial bounce frequency."""
    m = _finite(mass_kg, "mass_kg", positive=True)
    b0 = _finite(b0_tesla, "b0_tesla", positive=True)
    alpha = _finite(gradient_alpha_per_m2, "gradient_alpha_per_m2", positive=True)
    pitch = _finite(pitch_angle_deg, "pitch_angle_deg", positive=True)
    if pitch >= 90.0:
        raise ValueError("pitch_angle_deg must be in (0, 90)")
    e_tot = _finite(energy_j, "energy_j", positive=True)

    rad = math.radians(pitch)
    sin_th = math.sin(rad)
    cos_th = math.cos(rad)
    sin2 = sin_th * sin_th
    k_perp_0 = e_tot * sin2
    mu = k_perp_0 / b0
    mirror_ratio = 1.0 / sin2
    z_turn = (cos_th / sin_th) / math.sqrt(alpha)
    omega_bounce = math.sqrt((2.0 * mu * b0 * alpha) / m)

    return {
        "magnetic_moment_j_per_t": mu,
        "critical_mirror_ratio": mirror_ratio,
        "z_turn_m": z_turn,
        "bounce_omega_rad_s": omega_bounce,
        "bounce_period_s": (2.0 * math.pi) / omega_bounce,
    }
