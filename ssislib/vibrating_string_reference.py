"""Closed-form normal-mode dispersion reference for a discrete N-bead vibrating string."""

import math

from ssislib.vacuum_validation import _finite


def vibrating_string_mode(
    mode_n: int = 1,
    *,
    num_masses: int = 16,
    bead_mass_kg: float = 0.01,
    tension_n: float = 10.0,
    spacing_m: float = 0.05,
) -> dict[str, float]:
    """Return exact discrete normal-mode frequency and continuum-limit frequency."""
    if isinstance(mode_n, bool) or not isinstance(mode_n, int) or mode_n <= 0:
        raise ValueError("mode_n must be a positive integer")
    if isinstance(num_masses, bool) or not isinstance(num_masses, int) or num_masses <= 0:
        raise ValueError("num_masses must be a positive integer")
    if mode_n > num_masses:
        raise ValueError("mode_n must be <= num_masses")

    m = _finite(bead_mass_kg, "bead_mass_kg", positive=True)
    tension = _finite(tension_n, "tension_n", positive=True)
    a = _finite(spacing_m, "spacing_m", positive=True)

    omega_discrete = 2.0 * math.sqrt(tension / (m * a)) * math.sin(
        (mode_n * math.pi) / (2.0 * (num_masses + 1))
    )
    total_length = (num_masses + 1) * a
    wave_speed = math.sqrt((tension * a) / m)
    omega_continuum = (mode_n * math.pi * wave_speed) / total_length

    return {
        "omega_discrete_rad_s": omega_discrete,
        "omega_continuum_rad_s": omega_continuum,
        "period_discrete_s": (2.0 * math.pi) / omega_discrete,
        "wave_speed_mps": wave_speed,
    }
