"""Exam-science references from the induced-loop to Jeans-escape wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base. Formulas transferred unchanged from SSIS #246.
"""
import math
from ssislib.exam_science_common import (
    EARTH_MASS_KG,
    EARTH_RADIUS_M,
    E_CHARGE,
    G_GRAV,
    H_PLANCK,
    K_BOLTZMANN,
    M_ELECTRON,
    R_GAS,
    _positive_int,
)
from ssislib.vacuum_validation import _finite


def induced_loop_entry(
    time_s: float = 0.05,
    *,
    loop_width_m: float = 0.2,
    mass_kg: float = 0.05,
    resistance_ohm: float = 0.1,
    b_field_t: float = 0.5,
    v0_mps: float = 4.0,
) -> dict[str, float]:
    """Electromagnetic braking of a conducting rectangular loop entering a uniform B-field."""
    t = _finite(time_s, "time_s", nonnegative=True)
    w = _finite(loop_width_m, "loop_width_m", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    r_ohm = _finite(resistance_ohm, "resistance_ohm", positive=True)
    b = _finite(b_field_t, "b_field_t", positive=True)
    v0 = _finite(v0_mps, "v0_mps", nonnegative=True)
    tau = (m * r_ohm) / (b * b * w * w)
    v_t = v0 * math.exp(-t / tau)
    x_t = v0 * tau * (1.0 - math.exp(-t / tau))
    current = (b * w * v_t) / r_ohm
    joule_heat = 0.5 * m * (v0 * v0 - v_t * v_t)
    return {
        "tau_s": tau,
        "speed_mps": v_t,
        "distance_entered_m": x_t,
        "induced_current_a": current,
        "joule_heat_j": joule_heat,
    }


def gaussian_wavepacket_spread(
    time_s: float = 1.0e-12,
    *,
    initial_width_m: float = 1.0e-9,
    mass_kg: float = M_ELECTRON,
) -> dict[str, float]:
    """Free-particle Gaussian quantum wavepacket spreading width and Heisenberg uncertainty product."""
    t = _finite(time_s, "time_s", nonnegative=True)
    sig0 = _finite(initial_width_m, "initial_width_m", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    hbar = H_PLANCK / (2.0 * math.pi)
    sigma_p = hbar / (2.0 * sig0)
    tau_spread = (2.0 * m * sig0 * sig0) / hbar
    sigma_x = sig0 * math.sqrt(1.0 + (t / tau_spread) ** 2)
    return {
        "spreading_time_s": tau_spread,
        "position_width_m": sigma_x,
        "momentum_width_kg_mps": sigma_p,
        "uncertainty_product_j_s": sigma_x * sigma_p,
    }


def einstein_smoluchowski_diffusion(
    time_s: float = 1.0,
    *,
    particle_radius_m: float = 1.0e-7,
    viscosity_pa_s: float = 1.0e-3,
    temperature_k: float = 298.15,
    charge_valence: int = 1,
    dimension: int = 3,
) -> dict[str, float]:
    """Stokes-Einstein diffusion coefficient, ionic mobility, and Brownian mean-squared displacement."""
    t = _finite(time_s, "time_s", nonnegative=True)
    r = _finite(particle_radius_m, "particle_radius_m", positive=True)
    eta = _finite(viscosity_pa_s, "viscosity_pa_s", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    z_val = _positive_int(charge_valence, "charge_valence")
    d_dim = _positive_int(dimension, "dimension")
    gamma = 6.0 * math.pi * eta * r
    diff_coeff = (K_BOLTZMANN * temp) / gamma
    mobility = (z_val * E_CHARGE) / gamma
    return {
        "diffusion_coeff_m2_s": diff_coeff,
        "ionic_mobility_m2_v_s": mobility,
        "msd_m2": 2.0 * d_dim * diff_coeff * t,
    }


def cheng_prusoff_ic50(
    *,
    ligand_nm: float = 10.0,
    ligand_kd_nm: float = 5.0,
    inhibitor_nm: float = 30.0,
    inhibitor_ki_nm: float = 10.0,
) -> dict[str, float]:
    """Cheng-Prusoff competitive inhibitor IC50 and fractional receptor occupancy."""
    lig = _finite(ligand_nm, "ligand_nm", nonnegative=True)
    kd = _finite(ligand_kd_nm, "ligand_kd_nm", positive=True)
    inh = _finite(inhibitor_nm, "inhibitor_nm", nonnegative=True)
    ki = _finite(inhibitor_ki_nm, "inhibitor_ki_nm", positive=True)
    ic50 = ki * (1.0 + lig / kd)
    occ = (lig / kd) / (1.0 + lig / kd + inh / ki)
    occ_0 = (lig / kd) / (1.0 + lig / kd)
    return {
        "ic50_nm": ic50,
        "fractional_occupancy": occ,
        "relative_activity": occ / occ_0 if occ_0 > 0.0 else 0.0,
    }


def guyton_cardiac_equilibrium(
    *,
    mean_systemic_pressure_mmhg: float = 7.0,
    venous_resistance_mmhg_min_l: float = 1.4,
    starling_slope_l_min_mmhg: float = 2.5,
) -> dict[str, float]:
    """Guyton venous-return and Frank-Starling cardiac output equilibrium."""
    p_msf = _finite(mean_systemic_pressure_mmhg, "mean_systemic_pressure_mmhg", nonnegative=True)
    r_vr = _finite(venous_resistance_mmhg_min_l, "venous_resistance_mmhg_min_l", positive=True)
    k_st = _finite(starling_slope_l_min_mmhg, "starling_slope_l_min_mmhg", positive=True)
    p_ra_eq = p_msf / (1.0 + k_st * r_vr)
    co_eq = k_st * p_ra_eq
    return {
        "equilibrium_pra_mmhg": p_ra_eq,
        "equilibrium_cardiac_output_l_min": co_eq,
        "max_venous_return_l_min": p_msf / r_vr,
    }


def jeans_atmospheric_escape(
    *,
    planet_mass_kg: float = EARTH_MASS_KG,
    planet_radius_m: float = EARTH_RADIUS_M,
    exobase_temp_k: float = 1000.0,
    molar_mass_kg_mol: float = 0.00201588,
) -> dict[str, float]:
    """Jeans thermal atmospheric escape parameter, escape speed, and molecular RMS speed."""
    m_p = _finite(planet_mass_kg, "planet_mass_kg", positive=True)
    r_p = _finite(planet_radius_m, "planet_radius_m", positive=True)
    temp = _finite(exobase_temp_k, "exobase_temp_k", positive=True)
    m_mol = _finite(molar_mass_kg_mol, "molar_mass_kg_mol", positive=True)
    v_esc = math.sqrt((2.0 * G_GRAV * m_p) / r_p)
    v_rms = math.sqrt((3.0 * R_GAS * temp) / m_mol)
    jeans_lam = (G_GRAV * m_p * m_mol) / (R_GAS * temp * r_p)
    return {
        "escape_speed_mps": v_esc,
        "rms_speed_mps": v_rms,
        "jeans_parameter": jeans_lam,
        "is_thermally_retained": 1.0 if jeans_lam >= 6.0 else 0.0,
    }


MODELS = {
    "induced_loop_entry": induced_loop_entry,
    "gaussian_wavepacket_spread": gaussian_wavepacket_spread,
    "einstein_smoluchowski_diffusion": einstein_smoluchowski_diffusion,
    "cheng_prusoff_ic50": cheng_prusoff_ic50,
    "guyton_cardiac_equilibrium": guyton_cardiac_equilibrium,
    "jeans_atmospheric_escape": jeans_atmospheric_escape,
}
