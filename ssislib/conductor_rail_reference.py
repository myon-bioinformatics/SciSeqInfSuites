"""Independent analytic reference for a conducting rod on magnetic rails (stdlib only).

Covers both resistor-loaded rails (exponential decay tau = m*R/(B*L)^2) and
capacitor-plus-resistor rails (terminal speed v_inf = m*v0 / (m + C*(B*L)^2)).
"""

from __future__ import annotations

import math

from ssislib.math_primitives import relaxation_weights
from ssislib.vacuum_validation import _finite


def conductor_rail_resistor(
    time_s: float,
    *,
    mass_kg: float = 0.2,
    b_tesla: float = 0.5,
    length_m: float = 0.4,
    resistance_ohm: float = 2.0,
    v0_mps: float = 5.0,
) -> dict[str, float]:
    """Return closed-form speed, current, and Joule heat for resistor-loaded rails."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    b = _finite(b_tesla, "b_tesla", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    r = _finite(resistance_ohm, "resistance_ohm", positive=True)
    v0 = _finite(v0_mps, "v0_mps", nonnegative=True)

    bl = b * length
    tau = (m * r) / (bl * bl)
    decay, rise = relaxation_weights(t / tau)
    v = v0 * decay
    i_curr = (bl * v) / r
    e0 = 0.5 * m * v0 * v0
    # The integral of squared current uses 1 - decay**2 = rise * (1 + decay).
    joule_heat = e0 * rise * (1.0 + decay)
    return {
        "time_s": t,
        "tau_s": tau,
        "velocity_mps": v,
        "current_a": i_curr,
        "joule_heat_j": joule_heat,
        "kinetic_energy_j": 0.5 * m * v * v,
    }


def conductor_rail_capacitor(
    time_s: float,
    *,
    mass_kg: float = 0.2,
    b_tesla: float = 0.5,
    length_m: float = 0.4,
    resistance_ohm: float = 2.0,
    capacitance_f: float = 0.5,
    v0_mps: float = 5.0,
) -> dict[str, float]:
    """Return closed-form velocity, charge, and energies for R-C-loaded magnetic rails."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    b = _finite(b_tesla, "b_tesla", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    r = _finite(resistance_ohm, "resistance_ohm", positive=True)
    c = _finite(capacitance_f, "capacitance_f", positive=True)
    v0 = _finite(v0_mps, "v0_mps", nonnegative=True)

    bl = b * length
    c_bl2 = c * bl * bl
    v_inf = (m / (m + c_bl2)) * v0
    tau_c = (m * c * r) / (m + c_bl2)
    decay, rise = relaxation_weights(t / tau_c)
    v = math.sumprod((v0, v_inf), (decay, rise))
    q = c * bl * v_inf * rise
    # Ohm's law: I=(BL*v-Q/C)/R; the capacitor is initially uncharged.
    i0 = (bl * v0) / r
    i_curr = i0 * decay
    ke = 0.5 * m * v * v
    cap_e = (q * q) / (2.0 * c)
    joule_heat = 0.5 * r * i0 * i0 * tau_c * rise * (1.0 + decay)
    return {
        "time_s": t,
        "tau_s": tau_c,
        "v_terminal_mps": v_inf,
        "velocity_mps": v,
        "charge_c": q,
        "current_a": i_curr,
        "kinetic_energy_j": ke,
        "capacitor_energy_j": cap_e,
        "joule_heat_j": joule_heat,
    }
