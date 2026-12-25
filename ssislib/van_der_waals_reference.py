"""Closed-form Van der Waals real-gas critical point and state equation reference."""

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite


def van_der_waals_critical(
    *,
    a_pa_m6_per_mol2: float = 0.3658,
    b_m3_per_mol: float = 4.267e-5,
    temperature_k: float = 300.0,
    molar_volume_m3_per_mol: float = 1.0e-3,
) -> dict[str, float]:
    """Return critical Tc, Pc, Vc, Zc=3/8, and pressure P(T, Vm)."""
    a = _finite(a_pa_m6_per_mol2, "a_pa_m6_per_mol2", positive=True)
    b = _finite(b_m3_per_mol, "b_m3_per_mol", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    vm = _finite(molar_volume_m3_per_mol, "molar_volume_m3_per_mol", positive=True)
    if vm <= b:
        raise ValueError("molar_volume_m3_per_mol must be > b_m3_per_mol")

    t_c = (8.0 * a) / (27.0 * R_GAS * b)
    p_c = a / (27.0 * b * b)
    v_c = 3.0 * b
    z_c = (p_c * v_c) / (R_GAS * t_c)
    pressure = (R_GAS * temp) / (vm - b) - a / (vm * vm)

    return {
        "critical_temp_k": t_c,
        "critical_pressure_pa": p_c,
        "critical_molar_volume_m3_per_mol": v_c,
        "critical_compressibility": z_c,
        "pressure_pa": pressure,
    }
