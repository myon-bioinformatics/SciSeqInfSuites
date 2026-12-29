"""Exam-science references from the Thomson-e/m to Seebeck-generator wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import E_CHARGE, M_ELECTRON, R_GAS, STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def thomson_em_deflection(
    *,
    e_field_v_m: float = 2.0e4,
    b_field_t: float = 1.0e-3,
    charge_c: float = E_CHARGE,
    mass_kg: float = M_ELECTRON,
) -> dict[str, float]:
    """J.J. Thomson crossed-field velocity selector speed, cyclotron radius, and specific charge."""
    e_val = _finite(e_field_v_m, "e_field_v_m", nonnegative=True)
    b_val = _finite(b_field_t, "b_field_t", positive=True)
    q = _finite(charge_c, "charge_c", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    speed = e_val / b_val
    radius = (m * speed) / (q * b_val) if speed > 0.0 else 0.0
    return {
        "selected_speed_mps": speed,
        "cyclotron_radius_m": radius,
        "specific_charge_c_kg": q / m,
    }


def raoult_binary_vle(
    liquid_x_a: float = 0.4,
    *,
    p_star_a_kpa: float = 80.0,
    p_star_b_kpa: float = 20.0,
) -> dict[str, float]:
    """Raoult's law ideal binary vapor-liquid equilibrium total pressure and vapor composition."""
    xa = _finite(liquid_x_a, "liquid_x_a", nonnegative=True)
    if xa > 1.0:
        raise ValueError("liquid_x_a must be <= 1.0")
    pa_star = _finite(p_star_a_kpa, "p_star_a_kpa", positive=True)
    pb_star = _finite(p_star_b_kpa, "p_star_b_kpa", positive=True)
    pa = xa * pa_star
    pb = (1.0 - xa) * pb_star
    p_tot = pa + pb
    ya = pa / p_tot
    return {
        "total_pressure_kpa": p_tot,
        "vapor_y_a": ya,
        "relative_volatility": pa_star / pb_star,
    }


def chevron_protein_folding(
    denaturant_m: float = 2.0,
    *,
    kf0_per_s: float = 100.0,
    ku0_per_s: float = 0.01,
    m_f_j_mol_m: float = 4000.0,
    m_u_j_mol_m: float = 2000.0,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """Two-state protein folding Chevron plot rates, folding free energy, and midpoint denaturant."""
    d_conc = _finite(denaturant_m, "denaturant_m", nonnegative=True)
    kf0 = _finite(kf0_per_s, "kf0_per_s", positive=True)
    ku0 = _finite(ku0_per_s, "ku0_per_s", positive=True)
    mf = _finite(m_f_j_mol_m, "m_f_j_mol_m", positive=True)
    mu = _finite(m_u_j_mol_m, "m_u_j_mol_m", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    rt = R_GAS * temp
    kf = kf0 * math.exp(-(mf * d_conc) / rt)
    ku = ku0 * math.exp((mu * d_conc) / rt)
    dg_fold = -rt * math.log(kf / ku)
    d_midpoint = (rt * math.log(kf0 / ku0)) / (mf + mu)
    return {
        "folding_rate_per_s": kf,
        "unfolding_rate_per_s": ku,
        "observed_rate_per_s": kf + ku,
        "delta_g_fold_j_mol": dg_fold,
        "midpoint_denaturant_m": d_midpoint,
    }


def hodgkin_potassium_gate(
    *,
    alpha_n_per_ms: float = 0.3,
    beta_n_per_ms: float = 0.1,
    g_k_max_ms_cm2: float = 36.0,
) -> dict[str, float]:
    """Hodgkin-Huxley potassium channel steady-state gating n_inf, tau_n, and conductance."""
    alpha = _finite(alpha_n_per_ms, "alpha_n_per_ms", nonnegative=True)
    beta = _finite(beta_n_per_ms, "beta_n_per_ms", nonnegative=True)
    if alpha + beta <= 0.0:
        raise ValueError("alpha_n_per_ms + beta_n_per_ms must be > 0")
    g_bar = _finite(g_k_max_ms_cm2, "g_k_max_ms_cm2", positive=True)
    n_inf = alpha / (alpha + beta)
    tau_n = 1.0 / (alpha + beta)
    return {
        "n_steady": n_inf,
        "tau_n_ms": tau_n,
        "open_probability": n_inf ** 4,
        "conductance_ms_cm2": g_bar * (n_inf ** 4),
    }


def gravity_wave_dispersion(
    wavelength_m: float = 100.0,
    *,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Deep-water surface gravity wave dispersion: angular frequency, phase speed, and group speed."""
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    k = (2.0 * math.pi) / lam
    omega = math.sqrt(g * k)
    c_phase = omega / k
    c_group = 0.5 * c_phase
    return {
        "wavenumber_rad_m": k,
        "angular_frequency_rad_s": omega,
        "phase_speed_mps": c_phase,
        "group_speed_mps": c_group,
        "period_s": (2.0 * math.pi) / omega,
    }


def seebeck_thermoelectric_generator(
    *,
    seebeck_coeff_v_k: float = 2.0e-4,
    delta_t_k: float = 150.0,
    internal_resistance_ohm: float = 2.0,
    load_resistance_ohm: float = 2.0,
) -> dict[str, float]:
    """Seebeck thermoelectric generator open-circuit voltage, current, and load power."""
    alpha = _finite(seebeck_coeff_v_k, "seebeck_coeff_v_k", positive=True)
    dt = _finite(delta_t_k, "delta_t_k", nonnegative=True)
    r_i = _finite(internal_resistance_ohm, "internal_resistance_ohm", positive=True)
    r_l = _finite(load_resistance_ohm, "load_resistance_ohm", nonnegative=True)
    v_oc = alpha * dt
    current = v_oc / (r_i + r_l)
    power = current * current * r_l
    max_power = (v_oc * v_oc) / (4.0 * r_i)
    return {
        "open_circuit_voltage_v": v_oc,
        "current_a": current,
        "load_power_w": power,
        "max_matched_power_w": max_power,
    }


MODELS = {
    "thomson_em_deflection": thomson_em_deflection,
    "raoult_binary_vle": raoult_binary_vle,
    "chevron_protein_folding": chevron_protein_folding,
    "hodgkin_potassium_gate": hodgkin_potassium_gate,
    "gravity_wave_dispersion": gravity_wave_dispersion,
    "seebeck_thermoelectric_generator": seebeck_thermoelectric_generator,
}
