"""Closed-form Hall effect equilibrium voltage and drift-velocity reference."""

from ssislib.exam_science_common import E_CHARGE
from ssislib.vacuum_validation import _finite


def hall_voltage_equilibrium(
    *,
    current_a: float = 2.0,
    bz_tesla: float = 0.8,
    width_m: float = 0.01,
    thickness_m: float = 0.001,
    carrier_density_per_m3: float = 8.5e28,
    carrier_charge_c: float = E_CHARGE,
) -> dict[str, float]:
    """Return drift velocity, Hall field, Hall voltage, and Hall coefficient."""
    curr = _finite(current_a, "current_a")
    bz = _finite(bz_tesla, "bz_tesla")
    w = _finite(width_m, "width_m", positive=True)
    d = _finite(thickness_m, "thickness_m", positive=True)
    n = _finite(carrier_density_per_m3, "carrier_density_per_m3", positive=True)
    q = _finite(carrier_charge_c, "carrier_charge_c")
    if q == 0.0:
        raise ValueError("carrier_charge_c must be non-zero")

    v_drift = curr / (n * abs(q) * w * d)
    hall_field = v_drift * bz
    hall_voltage = hall_field * w
    hall_coeff = 1.0 / (n * q)

    return {
        "drift_velocity_mps": v_drift,
        "hall_field_v_per_m": hall_field,
        "hall_voltage_v": hall_voltage,
        "hall_coefficient_m3_per_c": hall_coeff,
    }
