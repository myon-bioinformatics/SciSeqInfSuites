"""Closed-form analytic reference for eddy-current braking of a conducting loop."""

from ssislib.vacuum_validation import _finite


def eddy_brake_entry(
    *,
    mass_kg: float = 0.1,
    resistance_ohm: float = 0.5,
    b_tesla: float = 1.0,
    width_m: float = 0.2,
    loop_length_m: float = 0.3,
    v0_mps: float = 2.0,
) -> dict[str, float | bool]:
    """Return critical entry velocity, pass-through flag, exit velocity, and Joule heat."""
    m = _finite(mass_kg, "mass_kg", positive=True)
    r = _finite(resistance_ohm, "resistance_ohm", positive=True)
    b = _finite(b_tesla, "b_tesla", positive=True)
    w = _finite(width_m, "width_m", positive=True)
    length = _finite(loop_length_m, "loop_length_m", positive=True)
    v0 = _finite(v0_mps, "v0_mps", positive=True)

    k_drag = (b * b * w * w) / (m * r)
    v_crit = k_drag * length
    passes = v0 > v_crit
    e0 = 0.5 * m * v0 * v0

    if passes:
        v_exit = v0 - v_crit
        stop_dist = length
        joule_heat = 0.5 * m * v_crit * (v0 + v_exit)
    else:
        v_exit = 0.0
        stop_dist = v0 / k_drag
        joule_heat = e0

    return {
        "v_crit_mps": v_crit,
        "passes_through": passes,
        "exit_velocity_mps": v_exit,
        "stopping_distance_m": stop_dist,
        "joule_heat_j": joule_heat,
    }
