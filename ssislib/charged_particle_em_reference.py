"""Closed-form analytic reference for a charged particle in uniform crossed E and B fields."""

import math

from ssislib.vacuum_validation import _finite


def charged_particle_cyclotron_drift(
    time_s: float,
    *,
    mass_kg: float = 1.0,
    charge_c: float = 1.0,
    bz_tesla: float = 2.0,
    ey_v_per_m: float = 1.0,
    vx0_mps: float = 1.0,
    vy0_mps: float = 0.0,
    vz0_mps: float = 0.5,
) -> dict[str, float]:
    """Return exact 3D position, velocity, cyclotron frequency, and E x B drift velocity."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    q = _finite(charge_c, "charge_c")
    if q == 0.0:
        raise ValueError("charge_c must be non-zero")
    bz = _finite(bz_tesla, "bz_tesla")
    if bz == 0.0:
        raise ValueError("bz_tesla must be non-zero")
    ey = _finite(ey_v_per_m, "ey_v_per_m")
    vx0 = _finite(vx0_mps, "vx0_mps")
    vy0 = _finite(vy0_mps, "vy0_mps")
    vz0 = _finite(vz0_mps, "vz0_mps")

    omega_c = (q * bz) / m
    v_drift_x = ey / bz
    rel_vx0 = vx0 - v_drift_x

    cos_wt = math.cos(omega_c * t)
    sin_wt = math.sin(omega_c * t)

    vx = v_drift_x + rel_vx0 * cos_wt + vy0 * sin_wt
    vy = -rel_vx0 * sin_wt + vy0 * cos_wt
    vz = vz0

    x = v_drift_x * t + (rel_vx0 * sin_wt + vy0 * (1.0 - cos_wt)) / omega_c
    y = (rel_vx0 * (cos_wt - 1.0) + vy0 * sin_wt) / omega_c
    z = vz0 * t

    ke = 0.5 * m * (vx * vx + vy * vy + vz * vz)
    e_work = q * ey * y

    return {
        "time_s": t,
        "omega_c_rad_s": omega_c,
        "v_drift_x_mps": v_drift_x,
        "x_m": x,
        "y_m": y,
        "z_m": z,
        "vx_mps": vx,
        "vy_mps": vy,
        "vz_mps": vz,
        "kinetic_energy_j": ke,
        "electric_work_j": e_work,
    }
