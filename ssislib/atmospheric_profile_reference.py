"""Closed-form hydrostatic atmospheric pressure, temperature, and density reference."""

import math

from ssislib.vacuum_validation import _finite

R_GAS = 8.314462618


def atmospheric_pressure_profile(
    altitude_m: float,
    *,
    p0_pa: float = 101325.0,
    t0_k: float = 288.15,
    lapse_rate_k_per_m: float = 0.0065,
    molar_mass_kg_per_mol: float = 0.0289644,
    g_mps2: float = 9.80665,
) -> dict[str, float]:
    """Return exact hydrostatic pressure, temperature, density, and scale height."""
    z = _finite(altitude_m, "altitude_m", nonnegative=True)
    p0 = _finite(p0_pa, "p0_pa", positive=True)
    t0 = _finite(t0_k, "t0_k", positive=True)
    gamma = _finite(lapse_rate_k_per_m, "lapse_rate_k_per_m", nonnegative=True)
    m_mol = _finite(molar_mass_kg_per_mol, "molar_mass_kg_per_mol", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)

    scale_height = (R_GAS * t0) / (m_mol * g)

    if gamma == 0.0:
        temp = t0
        pressure = p0 * math.exp(-z / scale_height)
    else:
        temp = t0 - gamma * z
        if temp <= 0.0:
            raise ValueError("altitude_m exceeds top of linear-lapse atmosphere (temperature <= 0 K)")
        exponent = (g * m_mol) / (R_GAS * gamma)
        pressure = p0 * math.exp(exponent * math.log1p(-(gamma * z) / t0))

    density = (pressure * m_mol) / (R_GAS * temp)
    return {
        "altitude_m": z,
        "temperature_k": temp,
        "pressure_pa": pressure,
        "density_kg_per_m3": density,
        "scale_height_m": scale_height,
    }
