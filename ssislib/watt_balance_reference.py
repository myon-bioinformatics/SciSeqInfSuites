"""Independent analytic reference for Watt (Kibble) balance mass determination (stdlib only).

Combines static force balance (m*g = B*L*I) and dynamic induction (V = B*L*v)
to eliminate B*L: m = (V * I) / (g * v), where velocity v can be obtained from
laser interferometry fringes (v = N * lambda / (2 * T)).
"""

from __future__ import annotations

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def laser_interferometer_velocity(
    fringe_count: float,
    wavelength_m: float,
    duration_s: float,
) -> float:
    """Return coil speed v = N * lambda / (2 * T) from Michelson laser fringes."""
    n = _finite(fringe_count, "fringe_count", positive=True)
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    dur = _finite(duration_s, "duration_s", positive=True)
    return (n * lam) / (2.0 * dur)


def watt_balance_mass(
    voltage_v: float,
    current_a: float,
    velocity_mps: float,
    *,
    gravity: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return mass m = (V * I) / (g * v) without requiring B or L."""
    v_emf = _finite(voltage_v, "voltage_v", positive=True)
    i_curr = _finite(current_a, "current_a", positive=True)
    vel = _finite(velocity_mps, "velocity_mps", positive=True)
    g = _finite(gravity, "gravity", positive=True)
    return (v_emf * i_curr) / (g * vel)


def watt_balance_reference(
    voltage_v: float,
    current_a: float,
    fringe_count: float,
    wavelength_m: float,
    duration_s: float,
    *,
    gravity: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Compute velocity, electrical power, and mass from laser-interferometer Watt balance."""
    v_emf = _finite(voltage_v, "voltage_v", positive=True)
    i_curr = _finite(current_a, "current_a", positive=True)
    g = _finite(gravity, "gravity", positive=True)
    vel = laser_interferometer_velocity(fringe_count, wavelength_m, duration_s)
    mass = watt_balance_mass(v_emf, i_curr, vel, gravity=g)
    power = v_emf * i_curr
    return {
        "velocity_mps": vel,
        "electrical_power_w": power,
        "mechanical_power_w": mass * g * vel,
        "mass_kg": mass,
    }
