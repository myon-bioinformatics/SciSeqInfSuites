"""Exam-science references from the Curzon-Ahlborn to Reynolds-pipe wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import E_CHARGE
from ssislib.vacuum_validation import _finite


def curzon_ahlborn_engine(
    *,
    t_hot_k: float = 900.0,
    t_cold_k: float = 300.0,
    conductance_w_k: float = 100.0,
) -> dict[str, float]:
    """Endoreversible Curzon-Ahlborn heat engine efficiency and maximum power output."""
    th = _finite(t_hot_k, "t_hot_k", positive=True)
    tc = _finite(t_cold_k, "t_cold_k", positive=True)
    if tc >= th:
        raise ValueError("t_cold_k must be < t_hot_k")
    kappa = _finite(conductance_w_k, "conductance_w_k", positive=True)
    eta_carnot = 1.0 - (tc / th)
    eta_ca = 1.0 - math.sqrt(tc / th)
    p_max = 0.25 * kappa * ((math.sqrt(th) - math.sqrt(tc)) ** 2)
    return {
        "carnot_efficiency": eta_carnot,
        "curzon_ahlborn_efficiency": eta_ca,
        "max_power_w": p_max,
    }


def betatron_acceleration_condition(
    *,
    orbit_radius_m: float = 0.5,
    orbit_b_t: float = 0.4,
    avg_b_rate_t_s: float = 120.0,
    charge_c: float = E_CHARGE,
) -> dict[str, float]:
    """Wideroe betatron acceleration condition, induced tangential E-field, and orbit momentum."""
    r0 = _finite(orbit_radius_m, "orbit_radius_m", positive=True)
    b_orb = _finite(orbit_b_t, "orbit_b_t", nonnegative=True)
    dbar_b_dt = _finite(avg_b_rate_t_s, "avg_b_rate_t_s", nonnegative=True)
    q = _finite(charge_c, "charge_c", positive=True)
    e_theta = 0.5 * r0 * dbar_b_dt
    momentum = q * r0 * b_orb
    return {
        "required_avg_b_t": 2.0 * b_orb,
        "induced_e_field_v_m": e_theta,
        "orbit_momentum_kg_mps": momentum,
        "accelerating_force_n": q * e_theta,
    }


def mrna_birth_death_steady(
    *,
    transcription_rate_per_s: float = 0.05,
    mrna_decay_per_s: float = 0.002,
    translation_rate_per_s: float = 0.2,
    protein_decay_per_s: float = 0.0005,
) -> dict[str, float]:
    """Constitutive mRNA-protein birth-death steady-state means, burst size, and protein Fano factor."""
    km = _finite(transcription_rate_per_s, "transcription_rate_per_s", nonnegative=True)
    gm = _finite(mrna_decay_per_s, "mrna_decay_per_s", positive=True)
    kp = _finite(translation_rate_per_s, "translation_rate_per_s", nonnegative=True)
    gp = _finite(protein_decay_per_s, "protein_decay_per_s", positive=True)
    mean_m = km / gm
    mean_p = (kp / gp) * mean_m
    burst_b = kp / gm
    fano_p = 1.0 + (burst_b / (1.0 + gm / gp))
    return {
        "mean_mrna": mean_m,
        "mean_protein": mean_p,
        "translational_burst_size": burst_b,
        "protein_fano_factor": fano_p,
    }


def renal_clearance_extraction(
    *,
    plasma_glucose_mg_ml: float = 2.5,
    gfr_ml_min: float = 125.0,
    tm_glucose_mg_min: float = 375.0,
    urine_flow_ml_min: float = 1.5,
) -> dict[str, float]:
    """Renal glomerular filtration, Tm-limited tubular reabsorption, excretion, and clearance."""
    pg = _finite(plasma_glucose_mg_ml, "plasma_glucose_mg_ml", positive=True)
    gfr = _finite(gfr_ml_min, "gfr_ml_min", positive=True)
    tm = _finite(tm_glucose_mg_min, "tm_glucose_mg_min", nonnegative=True)
    v_dot = _finite(urine_flow_ml_min, "urine_flow_ml_min", positive=True)
    filtered = gfr * pg
    reabsorbed = min(filtered, tm)
    excreted = filtered - reabsorbed
    clearance = excreted / pg
    return {
        "filtered_load_mg_min": filtered,
        "reabsorbed_mg_min": reabsorbed,
        "excreted_mg_min": excreted,
        "glucose_clearance_ml_min": clearance,
        "urine_glucose_mg_ml": excreted / v_dot,
    }


def brunt_vaisala_buoyancy(
    *,
    ref_temp_k: float = 280.0,
    lapse_rate_dt_dz_k_m: float = -0.0065,
    dry_adiabatic_lapse_k_m: float = 0.0098,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Atmospheric Brunt-Vaisala buoyancy frequency squared and parcel oscillation period."""
    t0 = _finite(ref_temp_k, "ref_temp_k", positive=True)
    dt_dz = _finite(lapse_rate_dt_dz_k_m, "lapse_rate_dt_dz_k_m")
    gamma_d = _finite(dry_adiabatic_lapse_k_m, "dry_adiabatic_lapse_k_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    n_sq = (g / t0) * (dt_dz + gamma_d)
    if n_sq <= 0.0:
        raise ValueError("atmosphere must be statically stable (dT/dz + Gamma_d > 0)")
    n_freq = math.sqrt(n_sq)
    return {
        "n_squared_per_s2": n_sq,
        "buoyancy_omega_rad_s": n_freq,
        "buoyancy_period_s": (2.0 * math.pi) / n_freq,
    }


def reynolds_pipe_regime(
    velocity_mps: float = 0.05,
    *,
    diameter_m: float = 0.02,
    density_kg_m3: float = 1000.0,
    viscosity_pa_s: float = 1.0e-3,
) -> dict[str, float]:
    """Pipe Reynolds number, Darcy friction factor (laminar/Blasius), and pressure gradient."""
    v = _finite(velocity_mps, "velocity_mps", positive=True)
    d = _finite(diameter_m, "diameter_m", positive=True)
    rho = _finite(density_kg_m3, "density_kg_m3", positive=True)
    mu = _finite(viscosity_pa_s, "viscosity_pa_s", positive=True)
    re = (rho * v * d) / mu
    is_laminar = 1.0 if re < 2300.0 else 0.0
    f_darcy = (64.0 / re) if re < 2300.0 else (0.3164 * (re ** -0.25))
    dp_dl = f_darcy * (rho * v * v) / (2.0 * d)
    return {
        "reynolds_number": re,
        "is_laminar": is_laminar,
        "darcy_friction_factor": f_darcy,
        "pressure_gradient_pa_m": dp_dl,
    }


MODELS = {
    "curzon_ahlborn_engine": curzon_ahlborn_engine,
    "betatron_acceleration_condition": betatron_acceleration_condition,
    "mrna_birth_death_steady": mrna_birth_death_steady,
    "renal_clearance_extraction": renal_clearance_extraction,
    "brunt_vaisala_buoyancy": brunt_vaisala_buoyancy,
    "reynolds_pipe_regime": reynolds_pipe_regime,
}
