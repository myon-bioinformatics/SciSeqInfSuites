"""Closed-form Hamiltonian mechanics reference for 1-DOF / SHO physics.

Spring stiffness is in newtons per metre (N/m).

Provides H(q,p)=p²/(2m)+V(q), Hamilton equations, conserved phase-space
orbits for the simple harmonic oscillator, and a Hamilton–Jacobi residual
check for the known principal function. Optional thin-optics Snell identity
reuses ``fermat_refraction_reference`` (no duplicated Snell solver).

Quaternion / Cayley–Hamilton algebra belongs in Aoi — not here.
"""

from __future__ import annotations

import math

from ssislib.fermat_refraction_reference import snell_refraction_point
from ssislib.vacuum_validation import _finite


def sho_hamiltonian(
    q_m: float,
    p_kg_mps: float,
    *,
    mass_kg: float = 1.0,
    stiffness_newtons_per_meter: float = 4.0,
) -> dict[str, float]:
    """Return H, V, T and Hamilton RHS ḣq=∂H/∂p, ṗ=−∂H/∂q for a SHO."""
    q = _finite(q_m, "q_m")
    p = _finite(p_kg_mps, "p_kg_mps")
    m = _finite(mass_kg, "mass_kg", positive=True)
    k = _finite(stiffness_newtons_per_meter, "stiffness_newtons_per_meter", positive=True)

    kinetic = (p * p) / (2.0 * m)
    potential = 0.5 * k * q * q
    h = kinetic + potential
    q_dot = p / m
    p_dot = -k * q
    omega = math.sqrt(k / m)
    return {
        "q_m": q,
        "p_kg_mps": p,
        "hamiltonian_j": h,
        "kinetic_j": kinetic,
        "potential_j": potential,
        "q_dot_mps": q_dot,
        "p_dot_n": p_dot,
        "omega_rad_s": omega,
    }


def sho_phase_orbit(
    *,
    energy_j: float = 2.0,
    mass_kg: float = 1.0,
    stiffness_newtons_per_meter: float = 4.0,
    samples: int = 8,
) -> dict[str, float | list[dict[str, float]]]:
    """Sample the conserved-H ellipse q²/(2E/k) + p²/(2mE) = 1."""
    energy = _finite(energy_j, "energy_j", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    k = _finite(stiffness_newtons_per_meter, "stiffness_newtons_per_meter", positive=True)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 3:
        raise ValueError("samples must be an integer >= 3")

    a_q = math.sqrt(2.0 * energy / k)
    a_p = math.sqrt(2.0 * m * energy)
    omega = math.sqrt(k / m)
    points: list[dict[str, float]] = []
    h_min = math.inf
    h_max = -math.inf
    for i in range(samples):
        theta = 2.0 * math.pi * i / samples
        q = a_q * math.cos(theta)
        p = a_p * math.sin(theta)
        row = sho_hamiltonian(q, p, mass_kg=m, stiffness_newtons_per_meter=k)
        h_min = min(h_min, row["hamiltonian_j"])
        h_max = max(h_max, row["hamiltonian_j"])
        points.append(
            {
                "theta_rad": theta,
                "q_m": q,
                "p_kg_mps": p,
                "hamiltonian_j": row["hamiltonian_j"],
                "q_dot_mps": row["q_dot_mps"],
                "p_dot_n": row["p_dot_n"],
            }
        )
    return {
        "energy_j": energy,
        "omega_rad_s": omega,
        "q_amplitude_m": a_q,
        "p_amplitude_kg_mps": a_p,
        "hamiltonian_spread_j": h_max - h_min,
        "points": points,
    }


def sho_hamilton_jacobi_residual(
    q_m: float,
    time_s: float,
    *,
    energy_j: float = 2.0,
    mass_kg: float = 1.0,
    stiffness_newtons_per_meter: float = 4.0,
) -> dict[str, float]:
    """Check ∂S/∂t + H(q, ∂S/∂q) = 0 for the SHO principal function.

    With ``S(q,t;E) = W(q;E) − E t`` and ``p = ∂W/∂q = ±√(2m(E−½k q²))``,
    the Hamilton–Jacobi equation holds identically inside the classically
    allowed region ``|q| < √(2E/k)``.
    """
    q = _finite(q_m, "q_m")
    t = _finite(time_s, "time_s")
    energy = _finite(energy_j, "energy_j", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    k = _finite(stiffness_newtons_per_meter, "stiffness_newtons_per_meter", positive=True)

    turning = math.sqrt(2.0 * energy / k)
    if abs(q) >= turning:
        raise ValueError("q_m must lie strictly inside the turning points")

    # Action integral branch: take +p for W; ∂S/∂t = −E.
    p = math.sqrt(2.0 * m * (energy - 0.5 * k * q * q))
    # W = ∫ p dq' (indefinite not needed); HJ only uses ∂S/∂q = p and ∂S/∂t.
    dS_dq = p
    dS_dt = -energy
    h_on_char = sho_hamiltonian(q, dS_dq, mass_kg=m, stiffness_newtons_per_meter=k)["hamiltonian_j"]
    residual = dS_dt + h_on_char
    return {
        "q_m": q,
        "time_s": t,
        "energy_j": energy,
        "turning_point_m": turning,
        "p_from_dS_dq_kg_mps": dS_dq,
        "dS_dt_j": dS_dt,
        "hamiltonian_on_characteristic_j": h_on_char,
        "hamilton_jacobi_residual_j": residual,
    }


def thin_optics_snell_identity(
    *,
    n1: float = 1.0,
    n2: float = 1.5,
    y1_m: float = 1.0,
    y2_m: float = 1.0,
    dx_m: float = 1.5,
) -> dict[str, float]:
    """Hamiltonian characteristic-function / Snell check via Fermat reference."""
    return snell_refraction_point(n1=n1, n2=n2, y1_m=y1_m, y2_m=y2_m, dx_m=dx_m)
