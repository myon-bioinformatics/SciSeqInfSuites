"""Closed-form Gor'kov potential / radiation-force reference for acoustic traps.

Models a small compressible sphere in a 1-D standing or Marzo-style twin-lobe
ultrasound field. Defaults target 40 kHz airborne trapping. Returns pressure /
velocity amplitudes, Gor'kov potential U, and force F = −∇U for acceptance
against trap-center minima.

Does not simulate phased-array time-stepping (FFSS owns discrete sims).
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

# Air at STP / typical 40 kHz twin-trap defaults.
DEFAULT_FREQUENCY_HZ = 40_000.0
DEFAULT_SOUND_SPEED_MPS = 343.0
DEFAULT_FLUID_DENSITY_KG_M3 = 1.225
DEFAULT_PRESSURE_AMP_PA = 1000.0


def _contrast_factors(
    *,
    particle_density_kg_m3: float,
    particle_compressibility_1_pa: float,
    fluid_density_kg_m3: float,
    fluid_sound_speed_mps: float,
) -> tuple[float, float, float]:
    rho0 = _finite(fluid_density_kg_m3, "fluid_density_kg_m3", positive=True)
    c0 = _finite(fluid_sound_speed_mps, "fluid_sound_speed_mps", positive=True)
    rho_p = _finite(particle_density_kg_m3, "particle_density_kg_m3", positive=True)
    kappa_p = _finite(particle_compressibility_1_pa, "particle_compressibility_1_pa", nonnegative=True)
    kappa0 = 1.0 / (rho0 * c0 * c0)
    f1 = 1.0 - kappa_p / kappa0
    f2 = 2.0 * (rho_p - rho0) / (2.0 * rho_p + rho0)
    return f1, f2, kappa0


def standing_or_twin_field(
    z_m: float,
    *,
    frequency_hz: float = DEFAULT_FREQUENCY_HZ,
    sound_speed_mps: float = DEFAULT_SOUND_SPEED_MPS,
    fluid_density_kg_m3: float = DEFAULT_FLUID_DENSITY_KG_M3,
    pressure_amp_pa: float = DEFAULT_PRESSURE_AMP_PA,
) -> dict[str, float]:
    """Return time-averaged ⟨p²⟩ and ⟨v²⟩ for a twin-lobe / standing pattern.

    Pressure node (trap center for dense particles) sits at ``z = 0``:
    ``p_amp(z) = P0 sin(k z)``, with axial velocity antinode there.
    """
    z = _finite(z_m, "z_m")
    freq = _finite(frequency_hz, "frequency_hz", positive=True)
    c0 = _finite(sound_speed_mps, "sound_speed_mps", positive=True)
    rho0 = _finite(fluid_density_kg_m3, "fluid_density_kg_m3", positive=True)
    p0 = _finite(pressure_amp_pa, "pressure_amp_pa", positive=True)

    wavelength = c0 / freq
    k = 2.0 * math.pi / wavelength
    # Time averages for p = P0 sin(kz) cos(ωt), v_z = (P0/(ρ c)) cos(kz) sin(ωt).
    sin_kz = math.sin(k * z)
    cos_kz = math.cos(k * z)
    p_sq_avg = 0.5 * p0 * p0 * sin_kz * sin_kz
    v_amp = (p0 / (rho0 * c0)) * cos_kz
    v_sq_avg = 0.5 * v_amp * v_amp
    return {
        "z_m": z,
        "frequency_hz": freq,
        "wavelength_m": wavelength,
        "wavenumber_1_m": k,
        "pressure_amp_pa": abs(p0 * sin_kz),
        "velocity_amp_mps": abs(v_amp),
        "pressure_sq_avg_pa2": p_sq_avg,
        "velocity_sq_avg_m2_s2": v_sq_avg,
    }


def gorkov_potential(
    z_m: float,
    *,
    radius_m: float = 1.0e-3,
    particle_density_kg_m3: float = 1000.0,
    particle_compressibility_1_pa: float = 4.4e-10,
    frequency_hz: float = DEFAULT_FREQUENCY_HZ,
    sound_speed_mps: float = DEFAULT_SOUND_SPEED_MPS,
    fluid_density_kg_m3: float = DEFAULT_FLUID_DENSITY_KG_M3,
    pressure_amp_pa: float = DEFAULT_PRESSURE_AMP_PA,
) -> dict[str, float]:
    """Return Gor'kov potential U and axial force F_z = −dU/dz at ``z_m``."""
    r = _finite(radius_m, "radius_m", positive=True)
    field = standing_or_twin_field(
        z_m,
        frequency_hz=frequency_hz,
        sound_speed_mps=sound_speed_mps,
        fluid_density_kg_m3=fluid_density_kg_m3,
        pressure_amp_pa=pressure_amp_pa,
    )
    f1, f2, _kappa0 = _contrast_factors(
        particle_density_kg_m3=particle_density_kg_m3,
        particle_compressibility_1_pa=particle_compressibility_1_pa,
        fluid_density_kg_m3=fluid_density_kg_m3,
        fluid_sound_speed_mps=sound_speed_mps,
    )
    rho0 = _finite(fluid_density_kg_m3, "fluid_density_kg_m3", positive=True)
    c0 = _finite(sound_speed_mps, "sound_speed_mps", positive=True)
    p0 = _finite(pressure_amp_pa, "pressure_amp_pa", positive=True)
    k = field["wavenumber_1_m"]

    # U = 2π R³ [ (f1/(3 ρ c²)) ⟨p²⟩ − (f2 ρ / 2) ⟨v²⟩ ]
    # With the twin-lobe field this reduces to A sin²(kz) − B cos²(kz).
    z = field["z_m"]
    a_coeff = math.pi * (r ** 3) * f1 * p0 * p0 / (3.0 * rho0 * c0 * c0)
    b_coeff = math.pi * (r ** 3) * f2 * p0 * p0 / (2.0 * rho0 * c0 * c0)
    theta = k * z
    u = a_coeff * math.sin(theta) ** 2 - b_coeff * math.cos(theta) ** 2
    # F_z = −dU/dz = −k (A+B) sin(2 k z)
    force_z = -k * (a_coeff + b_coeff) * math.sin(2.0 * theta)
    # d²U/dz² = 2 k² (A+B) cos(2 k z)
    d2u_dz2 = 2.0 * k * k * (a_coeff + b_coeff) * math.cos(2.0 * theta)

    return {
        "z_m": z,
        "frequency_hz": field["frequency_hz"],
        "wavelength_m": field["wavelength_m"],
        "wavenumber_1_m": k,
        "f1_compressibility": f1,
        "f2_density": f2,
        "potential_j": u,
        "force_z_n": force_z,
        "d2u_dz2_j_m2": d2u_dz2,
        "pressure_sq_avg_pa2": field["pressure_sq_avg_pa2"],
        "velocity_sq_avg_m2_s2": field["velocity_sq_avg_m2_s2"],
    }


def trap_center_acceptance(
    *,
    offset_m: float = 5.0e-4,
    radius_m: float = 1.0e-3,
    particle_density_kg_m3: float = 1000.0,
    particle_compressibility_1_pa: float = 4.4e-10,
    frequency_hz: float = DEFAULT_FREQUENCY_HZ,
    sound_speed_mps: float = DEFAULT_SOUND_SPEED_MPS,
    fluid_density_kg_m3: float = DEFAULT_FLUID_DENSITY_KG_M3,
    pressure_amp_pa: float = DEFAULT_PRESSURE_AMP_PA,
) -> dict[str, float | bool]:
    """Acceptance pack: force≈0 and Hessian>0 at center; restoring force nearby."""
    offset = _finite(offset_m, "offset_m", positive=True)
    center = gorkov_potential(
        0.0,
        radius_m=radius_m,
        particle_density_kg_m3=particle_density_kg_m3,
        particle_compressibility_1_pa=particle_compressibility_1_pa,
        frequency_hz=frequency_hz,
        sound_speed_mps=sound_speed_mps,
        fluid_density_kg_m3=fluid_density_kg_m3,
        pressure_amp_pa=pressure_amp_pa,
    )
    plus = gorkov_potential(
        offset,
        radius_m=radius_m,
        particle_density_kg_m3=particle_density_kg_m3,
        particle_compressibility_1_pa=particle_compressibility_1_pa,
        frequency_hz=frequency_hz,
        sound_speed_mps=sound_speed_mps,
        fluid_density_kg_m3=fluid_density_kg_m3,
        pressure_amp_pa=pressure_amp_pa,
    )
    minus = gorkov_potential(
        -offset,
        radius_m=radius_m,
        particle_density_kg_m3=particle_density_kg_m3,
        particle_compressibility_1_pa=particle_compressibility_1_pa,
        frequency_hz=frequency_hz,
        sound_speed_mps=sound_speed_mps,
        fluid_density_kg_m3=fluid_density_kg_m3,
        pressure_amp_pa=pressure_amp_pa,
    )
    restoring = plus["force_z_n"] < 0.0 and minus["force_z_n"] > 0.0
    return {
        "force_at_center_n": center["force_z_n"],
        "potential_at_center_j": center["potential_j"],
        "hessian_at_center_j_m2": center["d2u_dz2_j_m2"],
        "force_at_plus_offset_n": plus["force_z_n"],
        "force_at_minus_offset_n": minus["force_z_n"],
        "potential_at_plus_offset_j": plus["potential_j"],
        "is_potential_minimum": center["d2u_dz2_j_m2"] > 0.0,
        "force_restores_toward_center": restoring,
        "accepted": (
            abs(center["force_z_n"]) <= 1.0e-15
            and center["d2u_dz2_j_m2"] > 0.0
            and restoring
            and plus["potential_j"] > center["potential_j"]
        ),
    }
