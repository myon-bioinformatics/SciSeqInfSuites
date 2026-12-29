"""Closed-form Stokes viscous settling reference (gravity - buoyancy - Stokes drag)."""

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.math_primitives import integrated_relaxation_weights
from ssislib.vacuum_validation import _finite


def stokes_settling_state(
    time_s: float,
    *,
    radius_m: float = 1.0e-3,
    rho_particle_kg_m3: float = 2500.0,
    rho_fluid_kg_m3: float = 1000.0,
    viscosity_pa_s: float = 0.05,
    g_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Return terminal velocity, relaxation time, Reynolds number, and exact (z, v) at time_s."""
    t = _finite(time_s, "time_s", nonnegative=True)
    a = _finite(radius_m, "radius_m", positive=True)
    rho_p = _finite(rho_particle_kg_m3, "rho_particle_kg_m3", positive=True)
    rho_f = _finite(rho_fluid_kg_m3, "rho_fluid_kg_m3", positive=True)
    eta = _finite(viscosity_pa_s, "viscosity_pa_s", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)

    tau = (2.0 * a * a * rho_p) / (9.0 * eta)
    v_term = (2.0 * a * a * (rho_p - rho_f) * g) / (9.0 * eta)
    u = t / tau

    rise, ramp = integrated_relaxation_weights(u)
    v = v_term * rise
    z = v_term * tau * ramp
    reynolds = (2.0 * rho_f * a * abs(v_term)) / eta

    return {
        "time_s": t,
        "tau_s": tau,
        "v_terminal_mps": v_term,
        "reynolds_number": reynolds,
        "velocity_mps": v,
        "distance_m": z,
    }
