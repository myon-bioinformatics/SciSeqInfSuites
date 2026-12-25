"""Closed-form ultracentrifuge sedimentation velocity and equilibrium profile reference."""

import math

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite


def ultracentrifuge_equilibrium(
    time_s: float,
    *,
    sedimentation_coeff_s: float = 4.5e-13,
    omega_rad_s: float = 5000.0,
    r0_m: float = 0.05,
    r_ref_m: float = 0.06,
    buoyant_molar_mass_kg_per_mol: float = 0.015,
    temperature_k: float = 293.15,
) -> dict[str, float]:
    """Return radial trajectory r(t) and equilibrium concentration ratio c(r_ref)/c(r0)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    s = _finite(sedimentation_coeff_s, "sedimentation_coeff_s", positive=True)
    omega = _finite(omega_rad_s, "omega_rad_s", positive=True)
    r0 = _finite(r0_m, "r0_m", positive=True)
    r_ref = _finite(r_ref_m, "r_ref_m", positive=True)
    m_b = _finite(buoyant_molar_mass_kg_per_mol, "buoyant_molar_mass_kg_per_mol", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)

    r_t = r0 * math.exp(s * omega * omega * t)
    v_sed = s * omega * omega * r_t
    conc_ratio = math.exp((m_b * omega * omega * (r_ref - r0) * (r_ref + r0)) / (2.0 * R_GAS * temp))

    return {
        "time_s": t,
        "radius_m": r_t,
        "sedimentation_velocity_mps": v_sed,
        "equilibrium_conc_ratio": conc_ratio,
    }
