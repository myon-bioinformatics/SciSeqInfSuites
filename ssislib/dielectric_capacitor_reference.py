"""Closed-form electrostatic capacitance, energy, and force on a dielectric slab."""

from ssislib.exam_science_common import EPSILON_0
from ssislib.parallel_plate_capacitor_reference import capacitor_energy_from_voltage
from ssislib.vacuum_validation import _finite


def dielectric_capacitor_force(
    *,
    voltage_v: float = 100.0,
    plate_length_m: float = 0.2,
    plate_width_m: float = 0.1,
    gap_m: float = 0.005,
    rel_permittivity: float = 4.0,
    insertion_m: float = 0.05,
) -> dict[str, float]:
    """Return capacitance, stored energy, and inward force under constant V and constant Q."""
    v = _finite(voltage_v, "voltage_v")
    length = _finite(plate_length_m, "plate_length_m", positive=True)
    width = _finite(plate_width_m, "plate_width_m", positive=True)
    gap = _finite(gap_m, "gap_m", positive=True)
    eps_r = _finite(rel_permittivity, "rel_permittivity", positive=True)
    if eps_r < 1.0:
        raise ValueError("rel_permittivity must be >= 1")
    x = _finite(insertion_m, "insertion_m", nonnegative=True)
    if x > length:
        raise ValueError("insertion_m must be <= plate_length_m")

    c_per_m = (EPSILON_0 * width) / gap
    cap = c_per_m * (length + (eps_r - 1.0) * x)
    dc_dx = c_per_m * (eps_r - 1.0)
    energy = capacitor_energy_from_voltage(cap, v)
    force_const_v = 0.5 * v * v * dc_dx
    charge = cap * v
    force_const_q = (0.5 * charge * charge * dc_dx) / (cap * cap)

    return {
        "capacitance_f": cap,
        "charge_c": charge,
        "stored_energy_j": energy,
        "force_const_v_n": force_const_v,
        "force_const_q_n": force_const_q,
    }
