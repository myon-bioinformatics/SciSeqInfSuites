"""Generalized closed-form reference catalog for University of Tokyo / Kyoto / Imperial Univ. science exams."""

import math
from typing import Any

from ssislib.vacuum_validation import _finite

G_GRAV = 6.67430e-11
E_CHARGE = 1.602176634e-19
M_ELECTRON = 9.1093837015e-31
H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
R_GAS = 8.314462618
RYDBERG_EV = 13.605693122994


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def atwood_machine(*, m1_kg: float = 3.0, m2_kg: float = 2.0, incline_deg: float = 90.0, mu_k: float = 0.0, gravity_mps2: float = 9.80665) -> dict[str, float]:
    """Atwood / inclined pulley acceleration and tension."""
    m1 = _finite(m1_kg, "m1_kg", positive=True)
    m2 = _finite(m2_kg, "m2_kg", positive=True)
    ang = _finite(incline_deg, "incline_deg", positive=True)
    if ang > 90.0:
        raise ValueError("incline_deg must be <= 90")
    mu = _finite(mu_k, "mu_k", nonnegative=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)

    theta = math.radians(ang)
    pull1 = m1 * g * math.sin(theta)
    friction1 = mu * m1 * g * math.cos(theta)
    drive = pull1 - m2 * g
    if abs(drive) <= friction1:
        acc = 0.0
    else:
        sign = 1.0 if drive > 0.0 else -1.0
        acc = (drive - sign * friction1) / (m1 + m2)
    tension = m2 * (g + acc)
    return {"acceleration_mps2": acc, "tension_n": tension}


def conical_pendulum(*, length_m: float = 1.0, angle_deg: float = 30.0, mass_kg: float = 1.0, gravity_mps2: float = 9.80665) -> dict[str, float]:
    """Conical pendulum angular speed, period, and string tension."""
    length = _finite(length_m, "length_m", positive=True)
    ang = _finite(angle_deg, "angle_deg", positive=True)
    if ang >= 90.0:
        raise ValueError("angle_deg must be < 90")
    mass = _finite(mass_kg, "mass_kg", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    theta = math.radians(ang)
    omega = math.sqrt(g / (length * math.cos(theta)))
    tension = mass * g / math.cos(theta)
    return {
        "omega_rad_s": omega,
        "period_s": (2.0 * math.pi) / omega,
        "tension_n": tension,
        "radius_m": length * math.sin(theta),
    }


def banked_curve(*, radius_m: float = 50.0, bank_deg: float = 20.0, gravity_mps2: float = 9.80665) -> dict[str, float]:
    """Frictionless banked curve design speed v = sqrt(g R tan(theta))."""
    r = _finite(radius_m, "radius_m", positive=True)
    ang = _finite(bank_deg, "bank_deg", positive=True)
    if ang >= 90.0:
        raise ValueError("bank_deg must be < 90")
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    theta = math.radians(ang)
    v = math.sqrt(g * r * math.tan(theta))
    return {"design_speed_mps": v, "normal_per_kg_mps2": g / math.cos(theta)}


def elastic_head_on_collision(*, m1_kg: float = 2.0, m2_kg: float = 3.0, v1_mps: float = 5.0, v2_mps: float = 0.0, restitution: float = 1.0) -> dict[str, float]:
    """1D head-on collision with restitution e in [0, 1] and kinetic energy loss."""
    m1 = _finite(m1_kg, "m1_kg", positive=True)
    m2 = _finite(m2_kg, "m2_kg", positive=True)
    u1 = _finite(v1_mps, "v1_mps")
    u2 = _finite(v2_mps, "v2_mps")
    e = _finite(restitution, "restitution", nonnegative=True)
    if e > 1.0:
        raise ValueError("restitution must be <= 1.0")
    total_m = m1 + m2
    v1_after = (m1 * u1 + m2 * u2 - m2 * e * (u1 - u2)) / total_m
    v2_after = (m1 * u1 + m2 * u2 + m1 * e * (u1 - u2)) / total_m
    ke_before = 0.5 * m1 * u1 * u1 + 0.5 * m2 * u2 * u2
    ke_after = 0.5 * m1 * v1_after * v1_after + 0.5 * m2 * v2_after * v2_after
    return {
        "v1_after_mps": v1_after,
        "v2_after_mps": v2_after,
        "ke_loss_j": ke_before - ke_after,
    }


def planetary_escape_orbit(*, central_mass_kg: float = 5.972e24, radius_m: float = 6.371e6) -> dict[str, float]:
    """First and second cosmic speeds for a spherical planet."""
    m = _finite(central_mass_kg, "central_mass_kg", positive=True)
    r = _finite(radius_m, "radius_m", positive=True)
    v1 = math.sqrt(G_GRAV * m / r)
    v2 = math.sqrt(2.0) * v1
    return {"first_cosmic_mps": v1, "second_cosmic_mps": v2}


def wheatstone_bridge_balance(*, r1_ohm: float = 100.0, r2_ohm: float = 200.0, r3_ohm: float = 150.0, r4_ohm: float = 300.0, v_supply_v: float = 10.0) -> dict[str, float]:
    """Open-circuit bridge potential difference V_BD and balance condition."""
    r1 = _finite(r1_ohm, "r1_ohm", positive=True)
    r2 = _finite(r2_ohm, "r2_ohm", positive=True)
    r3 = _finite(r3_ohm, "r3_ohm", positive=True)
    r4 = _finite(r4_ohm, "r4_ohm", positive=True)
    v = _finite(v_supply_v, "v_supply_v")
    v_b = v * r2 / (r1 + r2)
    v_d = v * r4 / (r3 + r4)
    return {
        "v_bridge_v": v_b - v_d,
        "is_balanced": 1.0 if abs(r1 * r4 - r2 * r3) < 1e-12 * max(r1 * r4, 1.0) else 0.0,
    }


def lorentz_velocity_selector(*, e_field_v_per_m: float = 1.0e4, b_field_t: float = 0.2, mass_kg: float = 1.6726e-27, charge_c: float = E_CHARGE) -> dict[str, float]:
    """Selected speed v = E/B and post-selector cyclotron radius."""
    e_f = _finite(e_field_v_per_m, "e_field_v_per_m", nonnegative=True)
    b_f = _finite(b_field_t, "b_field_t", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    q = _finite(charge_c, "charge_c")
    if q == 0.0:
        raise ValueError("charge_c must be non-zero")
    v_sel = e_f / b_f
    radius = (m * v_sel) / (abs(q) * b_f)
    return {"selected_speed_mps": v_sel, "cyclotron_radius_m": radius}


def thin_lens_optics(*, object_dist_m: float = 0.3, focal_length_m: float = 0.1) -> dict[str, float]:
    """Thin-lens image distance b and magnification m = -b/a."""
    a = _finite(object_dist_m, "object_dist_m", positive=True)
    f = _finite(focal_length_m, "focal_length_m")
    if f == 0.0:
        raise ValueError("focal_length_m must be non-zero")
    inv_b = 1.0 / f - 1.0 / a
    if abs(inv_b) < 1e-15:
        raise ValueError("object at focal point produces image at infinity")
    b = 1.0 / inv_b
    return {"image_dist_m": b, "magnification": -b / a, "is_real_image": 1.0 if b > 0.0 else 0.0}


def compton_scattering(*, wavelength_m: float = 1.0e-10, angle_deg: float = 90.0) -> dict[str, float]:
    """Compton wavelength shift and scattered photon energy."""
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    ang = _finite(angle_deg, "angle_deg", nonnegative=True)
    if ang > 180.0:
        raise ValueError("angle_deg must be <= 180")
    compton_len = H_PLANCK / (M_ELECTRON * C_LIGHT)
    delta_lam = compton_len * (1.0 - math.cos(math.radians(ang)))
    lam_after = lam + delta_lam
    e_in = (H_PLANCK * C_LIGHT) / lam
    e_out = (H_PLANCK * C_LIGHT) / lam_after
    return {
        "delta_wavelength_m": delta_lam,
        "scattered_wavelength_m": lam_after,
        "recoil_electron_energy_j": e_in - e_out,
    }


def bohr_hydrogen_transition(*, n_initial: int = 3, n_final: int = 2) -> dict[str, float]:
    """Bohr hydrogen transition energy (eV) and emitted/absorbed wavelength."""
    ni = _positive_int(n_initial, "n_initial")
    nf = _positive_int(n_final, "n_final")
    if ni == nf:
        raise ValueError("n_initial and n_final must differ")
    delta_e_ev = RYDBERG_EV * abs(1.0 / (nf * nf) - 1.0 / (ni * ni))
    delta_e_j = delta_e_ev * E_CHARGE
    wavelength_m = (H_PLANCK * C_LIGHT) / delta_e_j
    return {"photon_energy_ev": delta_e_ev, "wavelength_m": wavelength_m}


def arrhenius_kinetics(*, k1: float = 1.0e-3, t1_k: float = 300.0, k2: float = 4.0e-3, t2_k: float = 320.0) -> dict[str, float]:
    """Activation energy Ea and pre-exponential factor A from two temperatures."""
    r1 = _finite(k1, "k1", positive=True)
    t1 = _finite(t1_k, "t1_k", positive=True)
    r2 = _finite(k2, "k2", positive=True)
    t2 = _finite(t2_k, "t2_k", positive=True)
    if t1 == t2:
        raise ValueError("t1_k and t2_k must differ")
    ea = (R_GAS * math.log(r2 / r1)) / (1.0 / t1 - 1.0 / t2)
    a_pre = r1 * math.exp(ea / (R_GAS * t1))
    return {"activation_energy_j_per_mol": ea, "pre_exponential": a_pre}


def ideal_gas_cycle_efficiency(*, t_hot_k: float = 600.0, t_cold_k: float = 300.0, compression_ratio: float = 8.0, gamma: float = 1.4) -> dict[str, float]:
    """Carnot and ideal Otto thermal efficiencies."""
    th = _finite(t_hot_k, "t_hot_k", positive=True)
    tc = _finite(t_cold_k, "t_cold_k", positive=True)
    if tc >= th:
        raise ValueError("t_cold_k must be < t_hot_k")
    rc = _finite(compression_ratio, "compression_ratio", positive=True)
    if rc <= 1.0:
        raise ValueError("compression_ratio must be > 1.0")
    gam = _finite(gamma, "gamma", positive=True)
    if gam <= 1.0:
        raise ValueError("gamma must be > 1.0")
    return {
        "carnot_efficiency": 1.0 - tc / th,
        "otto_efficiency": 1.0 - rc ** (1.0 - gam),
    }


def hardy_weinberg_mutation_balance(*, mutation_rate: float = 1.0e-5, selection_coeff: float = 0.1) -> dict[str, float]:
    """Recessive deleterious mutation-selection equilibrium q* = sqrt(mu / s)."""
    mu = _finite(mutation_rate, "mutation_rate", nonnegative=True)
    s = _finite(selection_coeff, "selection_coeff", positive=True)
    if mu > s:
        raise ValueError("mutation_rate must be <= selection_coeff")
    q_star = math.sqrt(mu / s)
    return {"equilibrium_allele_freq": q_star, "carrier_freq": 2.0 * q_star * (1.0 - q_star)}


def seismic_two_layer_refraction(*, v1_mps: float = 4000.0, v2_mps: float = 6000.0, thickness_m: float = 10000.0) -> dict[str, float]:
    """Two-layer horizontal seismic critical angle and crossover distance."""
    v1 = _finite(v1_mps, "v1_mps", positive=True)
    v2 = _finite(v2_mps, "v2_mps", positive=True)
    h = _finite(thickness_m, "thickness_m", positive=True)
    if v2 <= v1:
        raise ValueError("v2_mps must exceed v1_mps for head-wave refraction")
    sin_ic = v1 / v2
    cos_ic = math.sqrt(1.0 - sin_ic * sin_ic)
    t_intercept = (2.0 * h * cos_ic) / v1
    x_cross = t_intercept / (1.0 / v1 - 1.0 / v2)
    return {
        "critical_angle_rad": math.asin(sin_ic),
        "intercept_time_s": t_intercept,
        "crossover_distance_m": x_cross,
    }


def helical_cyclotron_3d(
    *,
    mass_kg: float = 1.6726e-27,
    charge_c: float = E_CHARGE,
    b_field_t: float = 0.5,
    v_perp_mps: float = 1.0e5,
    v_parallel_mps: float = 5.0e4,
) -> dict[str, float]:
    """3D helical cyclotron radius, period, and pitch in uniform magnetic field."""
    m = _finite(mass_kg, "mass_kg", positive=True)
    q = _finite(charge_c, "charge_c")
    if q == 0.0:
        raise ValueError("charge_c must be non-zero")
    b = _finite(b_field_t, "b_field_t", positive=True)
    vp = _finite(v_perp_mps, "v_perp_mps", nonnegative=True)
    vz = _finite(v_parallel_mps, "v_parallel_mps")
    omega_c = (abs(q) * b) / m
    period = (2.0 * math.pi) / omega_c
    radius = vp / omega_c
    pitch = abs(vz) * period
    return {
        "cyclotron_omega_rad_s": omega_c,
        "cyclotron_period_s": period,
        "cyclotron_radius_m": radius,
        "helical_pitch_m": pitch,
    }


def malus_polarizer_chain(
    *,
    incident_intensity: float = 100.0,
    num_polarizers: int = 3,
    step_angle_deg: float = 30.0,
) -> dict[str, float]:
    """Malus's law intensity through an initial polarizer + N-1 rotated analyzers."""
    i0 = _finite(incident_intensity, "incident_intensity", nonnegative=True)
    n = _positive_int(num_polarizers, "num_polarizers")
    step_deg = _finite(step_angle_deg, "step_angle_deg")
    cos_sq = math.cos(math.radians(step_deg)) ** 2
    transmitted = 0.5 * i0 * (cos_sq ** (n - 1))
    return {
        "transmitted_intensity": transmitted,
        "transmission_ratio": transmitted / i0 if i0 > 0.0 else 0.0,
    }


def faraday_electrolysis(
    *,
    current_a: float = 2.0,
    duration_s: float = 964.8533212,
    molar_mass_g_per_mol: float = 63.546,
    valence: int = 2,
) -> dict[str, float]:
    """Faraday's law of electrolysis charge, moles of electrons, and deposited mass."""
    curr = _finite(current_a, "current_a", nonnegative=True)
    t = _finite(duration_s, "duration_s", nonnegative=True)
    mm = _finite(molar_mass_g_per_mol, "molar_mass_g_per_mol", positive=True)
    z = _positive_int(valence, "valence")
    faraday = 96485.33212
    charge_c = curr * t
    moles_e = charge_c / faraday
    moles_metal = moles_e / z
    return {
        "charge_c": charge_c,
        "moles_electrons": moles_e,
        "deposited_mass_g": moles_metal * mm,
    }


def clausius_clapeyron_vapor(
    *,
    t1_k: float = 373.15,
    p1_pa: float = 101325.0,
    delta_h_vap_j_per_mol: float = 40650.0,
    t2_k: float = 353.15,
) -> dict[str, float]:
    """Clausius-Clapeyron saturation vapor pressure P2 at temperature T2."""
    t1 = _finite(t1_k, "t1_k", positive=True)
    p1 = _finite(p1_pa, "p1_pa", positive=True)
    dh = _finite(delta_h_vap_j_per_mol, "delta_h_vap_j_per_mol", positive=True)
    t2 = _finite(t2_k, "t2_k", positive=True)
    p2 = p1 * math.exp(-(dh / R_GAS) * (1.0 / t2 - 1.0 / t1))
    return {"vapor_pressure_pa": p2, "pressure_ratio": p2 / p1}


def dna_melting_curve(
    *,
    temperature_k: float = 340.0,
    delta_h_j_per_mol: float = -280000.0,
    delta_s_j_per_mol_k: float = -800.0,
) -> dict[str, float]:
    """Two-state DNA duplex melting temperature Tm and double-stranded fraction."""
    temp = _finite(temperature_k, "temperature_k", positive=True)
    dh = _finite(delta_h_j_per_mol, "delta_h_j_per_mol")
    ds = _finite(delta_s_j_per_mol_k, "delta_s_j_per_mol_k")
    if dh >= 0.0 or ds >= 0.0:
        raise ValueError("delta_h_j_per_mol and delta_s_j_per_mol_k must be < 0 for duplex formation")
    tm = dh / ds
    delta_g = dh - temp * ds
    k_eq = math.exp(-delta_g / (R_GAS * temp))
    f_ds = k_eq / (1.0 + k_eq)
    return {"melting_temp_k": tm, "ds_fraction": f_ds, "ss_fraction": 1.0 - f_ds}


def moist_adiabatic_foehn(
    *,
    initial_temp_c: float = 20.0,
    lcl_height_m: float = 1000.0,
    ridge_height_m: float = 3000.0,
    dry_lapse_c_per_m: float = 0.0098,
    moist_lapse_c_per_m: float = 0.006,
) -> dict[str, float]:
    """Foehn effect leeward temperature after dry/moist ascent and dry descent."""
    t0 = _finite(initial_temp_c, "initial_temp_c")
    h_lcl = _finite(lcl_height_m, "lcl_height_m", nonnegative=True)
    h_ridge = _finite(ridge_height_m, "ridge_height_m", positive=True)
    gd = _finite(dry_lapse_c_per_m, "dry_lapse_c_per_m", positive=True)
    gm = _finite(moist_lapse_c_per_m, "moist_lapse_c_per_m", positive=True)
    if h_lcl > h_ridge:
        raise ValueError("lcl_height_m must be <= ridge_height_m")
    if gm >= gd:
        raise ValueError("moist_lapse_c_per_m must be < dry_lapse_c_per_m")

    t_lcl = t0 - gd * h_lcl
    t_ridge = t_lcl - gm * (h_ridge - h_lcl)
    t_leeward = t_ridge + gd * h_ridge
    return {
        "lcl_temp_c": t_lcl,
        "ridge_temp_c": t_ridge,
        "leeward_temp_c": t_leeward,
        "foehn_warming_c": t_leeward - t0,
    }


def ac_rlc_resonance(
    *,
    resistance_ohm: float = 10.0,
    inductance_h: float = 0.05,
    capacitance_f: float = 2.0e-5,
    drive_omega_rad_s: float = 1000.0,
    v_rms_v: float = 100.0,
) -> dict[str, float]:
    """Series AC RLC resonance frequency, quality factor Q, impedance Z, and I_rms."""
    r = _finite(resistance_ohm, "resistance_ohm", positive=True)
    l_val = _finite(inductance_h, "inductance_h", positive=True)
    c_val = _finite(capacitance_f, "capacitance_f", positive=True)
    omega = _finite(drive_omega_rad_s, "drive_omega_rad_s", positive=True)
    v_rms = _finite(v_rms_v, "v_rms_v", nonnegative=True)

    omega0 = 1.0 / math.sqrt(l_val * c_val)
    q_factor = (1.0 / r) * math.sqrt(l_val / c_val)
    reactance = omega * l_val - 1.0 / (omega * c_val)
    impedance = math.hypot(r, reactance)
    i_rms = v_rms / impedance
    return {
        "resonance_omega_rad_s": omega0,
        "quality_factor": q_factor,
        "impedance_ohm": impedance,
        "current_rms_a": i_rms,
        "phase_rad": math.atan2(reactance, r),
    }


def relativistic_constant_force(
    time_s: float = 1.0e7,
    *,
    force_n: float = 1.0e-22,
    mass_kg: float = 1.6726e-27,
) -> dict[str, float]:
    """Relativistic hyperbolic motion under constant force F: v(t) < c and gamma(t)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    f = _finite(force_n, "force_n")
    m = _finite(mass_kg, "mass_kg", positive=True)
    p = f * t
    mc = m * C_LIGHT
    gamma = math.hypot(1.0, p / mc)
    vel = p / (m * gamma)
    return {
        "momentum_kg_mps": p,
        "lorentz_gamma": gamma,
        "velocity_mps": vel,
        "beta": vel / C_LIGHT,
    }


def ostwald_dilution_law(
    *,
    concentration_mol_l: float = 0.1,
    ka: float = 1.8e-5,
) -> dict[str, float]:
    """Ostwald's dilution law ionization degree alpha and [H+] for weak electrolyte."""
    c = _finite(concentration_mol_l, "concentration_mol_l", positive=True)
    ka_val = _finite(ka, "ka", positive=True)
    alpha = (-ka_val + math.sqrt(ka_val * ka_val + 4.0 * ka_val * c)) / (2.0 * c)
    h_plus = c * alpha
    return {
        "ionization_degree": alpha,
        "h_plus_mol_l": h_plus,
        "ph": -math.log10(h_plus),
    }


def repressilator_oscillator(
    *,
    alpha_transcription: float = 20.0,
    hill_n: float = 2.5,
) -> dict[str, float]:
    """Symmetric 3-gene repressilator fixed point p* satisfying p*(1 + p*^n) = alpha."""
    alpha = _finite(alpha_transcription, "alpha_transcription", positive=True)
    n = _finite(hill_n, "hill_n", positive=True)
    lo, hi = 0.0, max(1.0, alpha)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid * (1.0 + mid**n) < alpha:
            lo = mid
        else:
            hi = mid
    p_star = 0.5 * (lo + hi)
    return {"symmetric_protein_star": p_star, "hill_n": n}


def goldman_hodgkin_katz_potential(
    *,
    temperature_k: float = 310.15,
    p_k: float = 1.0,
    p_na: float = 0.04,
    p_cl: float = 0.45,
    k_in_mm: float = 140.0,
    k_out_mm: float = 5.0,
    na_in_mm: float = 15.0,
    na_out_mm: float = 145.0,
    cl_in_mm: float = 10.0,
    cl_out_mm: float = 110.0,
) -> dict[str, float]:
    """Goldman-Hodgkin-Katz resting membrane potential (V and mV)."""
    temp = _finite(temperature_k, "temperature_k", positive=True)
    pk = _finite(p_k, "p_k", nonnegative=True)
    pna = _finite(p_na, "p_na", nonnegative=True)
    pcl = _finite(p_cl, "p_cl", nonnegative=True)
    ki = _finite(k_in_mm, "k_in_mm", nonnegative=True)
    ko = _finite(k_out_mm, "k_out_mm", nonnegative=True)
    nai = _finite(na_in_mm, "na_in_mm", nonnegative=True)
    nao = _finite(na_out_mm, "na_out_mm", nonnegative=True)
    cli = _finite(cl_in_mm, "cl_in_mm", nonnegative=True)
    clo = _finite(cl_out_mm, "cl_out_mm", nonnegative=True)

    num = pk * ko + pna * nao + pcl * cli
    den = pk * ki + pna * nai + pcl * clo
    if num <= 0.0 or den <= 0.0:
        raise ValueError("GHK numerator and denominator must be > 0")
    faraday = 96485.33212
    v_m = (R_GAS * temp / faraday) * math.log(num / den)
    return {"membrane_potential_v": v_m, "membrane_potential_mv": 1000.0 * v_m}


def friedmann_flat_cosmos(
    redshift_z: float = 1.0,
    *,
    h0_km_s_mpc: float = 70.0,
    omega_m: float = 0.3,
) -> dict[str, float]:
    """Flat Lambda-CDM Hubble parameter H(z) and deceleration parameter q0."""
    z = _finite(redshift_z, "redshift_z", nonnegative=True)
    h0 = _finite(h0_km_s_mpc, "h0_km_s_mpc", positive=True)
    om = _finite(omega_m, "omega_m", nonnegative=True)
    if om > 1.0:
        raise ValueError("omega_m must be <= 1.0 for flat Lambda-CDM with omega_lambda >= 0")
    ol = 1.0 - om
    hz = h0 * math.sqrt(om * ((1.0 + z) ** 3) + ol)
    q0 = 0.5 * om - ol
    return {
        "hubble_z_km_s_mpc": hz,
        "omega_lambda": ol,
        "deceleration_q0": q0,
    }


def rigid_body_rolling_energy(
    *,
    incline_deg: float = 30.0,
    inertia_beta: float = 0.5,
    height_m: float = 2.0,
    mass_kg: float = 1.0,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Rolling rigid body acceleration, bottom speed, and translational/rotational split."""
    ang = _finite(incline_deg, "incline_deg", positive=True)
    if ang >= 90.0:
        raise ValueError("incline_deg must be < 90")
    beta = _finite(inertia_beta, "inertia_beta", nonnegative=True)
    h = _finite(height_m, "height_m", nonnegative=True)
    mass = _finite(mass_kg, "mass_kg", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)

    acc = (g * math.sin(math.radians(ang))) / (1.0 + beta)
    v_bottom = math.sqrt((2.0 * g * h) / (1.0 + beta))
    e_total = mass * g * h
    return {
        "acceleration_mps2": acc,
        "bottom_speed_mps": v_bottom,
        "translational_fraction": 1.0 / (1.0 + beta),
        "rotational_fraction": beta / (1.0 + beta),
        "total_energy_j": e_total,
    }


def thin_film_interference(
    *,
    refractive_index: float = 1.38,
    thickness_m: float = 1.0e-7,
    wavelength_m: float = 5.52e-7,
    incidence_deg: float = 0.0,
) -> dict[str, float]:
    """Thin-film optical path difference 2 n d cos(theta_t) and phase-shifted reflectance proxy."""
    n = _finite(refractive_index, "refractive_index", positive=True)
    d = _finite(thickness_m, "thickness_m", positive=True)
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    inc = _finite(incidence_deg, "incidence_deg", nonnegative=True)
    if inc >= 90.0:
        raise ValueError("incidence_deg must be < 90")
    sin_t = math.sin(math.radians(inc)) / n
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
    opd = 2.0 * n * d * cos_t
    phase = (2.0 * math.pi * opd) / lam
    reflectance = math.sin(0.5 * phase) ** 2
    return {
        "optical_path_diff_m": opd,
        "interference_order": opd / lam,
        "reflectance_proxy": reflectance,
        "transmittance_proxy": 1.0 - reflectance,
    }


def solubility_product_common_ion(
    *,
    ksp: float = 1.8e-10,
    common_ion_mol_l: float = 0.01,
) -> dict[str, float]:
    """Molar solubility s of AB salt in presence of common ion concentration C."""
    ksp_val = _finite(ksp, "ksp", positive=True)
    c_comm = _finite(common_ion_mol_l, "common_ion_mol_l", nonnegative=True)
    pure_sol = math.sqrt(ksp_val)
    # Rationalize the positive root to avoid subtracting nearly equal terms.
    half_common = c_comm * 0.5
    solubility = ksp_val / (half_common + math.hypot(half_common, pure_sol)) if c_comm else pure_sol
    return {
        "solubility_mol_l": solubility,
        "pure_water_solubility_mol_l": pure_sol,
        "suppression_ratio": solubility / pure_sol,
    }


def monod_wyman_changeux(
    *,
    ligand_alpha: float = 2.0,
    allosteric_l: float = 100.0,
    affinity_ratio_c: float = 0.01,
    subunits_n: int = 4,
) -> dict[str, float]:
    """MWC concerted allosteric model fractional saturation Y and R-state fraction."""
    alpha = _finite(ligand_alpha, "ligand_alpha", nonnegative=True)
    l_const = _finite(allosteric_l, "allosteric_l", positive=True)
    c = _finite(affinity_ratio_c, "affinity_ratio_c", nonnegative=True)
    if c > 1.0:
        raise ValueError("affinity_ratio_c must be <= 1.0")
    n = _positive_int(subunits_n, "subunits_n")

    r_term = (1.0 + alpha) ** n
    t_term = l_const * ((1.0 + c * alpha) ** n)
    r_frac = r_term / (r_term + t_term)
    num = l_const * c * alpha * ((1.0 + c * alpha) ** (n - 1)) + alpha * ((1.0 + alpha) ** (n - 1))
    den = t_term + r_term
    return {"saturation_y": num / den, "r_state_fraction": r_frac}


def ross_macdonald_vector(
    *,
    vector_host_ratio_m: float = 2.0,
    biting_rate_a: float = 0.3,
    b_v_to_h: float = 0.4,
    c_h_to_v: float = 0.4,
    recovery_r: float = 0.05,
    vector_mortality_mu: float = 0.1,
) -> dict[str, float]:
    """Ross-Macdonald vector-borne disease R0 and endemic equilibrium (Ih*, Iv*)."""
    m = _finite(vector_host_ratio_m, "vector_host_ratio_m", positive=True)
    a = _finite(biting_rate_a, "biting_rate_a", positive=True)
    b = _finite(b_v_to_h, "b_v_to_h", positive=True)
    c = _finite(c_h_to_v, "c_h_to_v", positive=True)
    r = _finite(recovery_r, "recovery_r", positive=True)
    mu = _finite(vector_mortality_mu, "vector_mortality_mu", positive=True)

    r0 = (m * a * a * b * c) / (r * mu)
    if r0 <= 1.0:
        ih_star, iv_star = 0.0, 0.0
    else:
        ih_star = (r0 - 1.0) / (r0 + (a * c) / mu)
        iv_star = ((a * c) * ih_star) / (mu + a * c * ih_star)
    return {
        "r0": r0,
        "host_infected_steady": ih_star,
        "vector_infected_steady": iv_star,
    }


def two_layer_greenhouse(
    *,
    absorbed_solar_w_m2: float = 240.0,
    emissivity: float = 0.85,
) -> dict[str, float]:
    """Two-layer radiative-equilibrium atmospheric greenhouse temperatures (Ts, T1, T2)."""
    f_sol = _finite(absorbed_solar_w_m2, "absorbed_solar_w_m2", positive=True)
    eps = _finite(emissivity, "emissivity", positive=True)
    if eps > 1.0:
        raise ValueError("emissivity must be <= 1.0")
    sigma = 5.670374419e-8

    flux_s = ((2.0 + eps) / (2.0 - eps)) * f_sol
    flux_1 = ((1.0 + eps) / (2.0 - eps)) * f_sol
    flux_2 = (1.0 / (2.0 - eps)) * f_sol
    return {
        "surface_temp_k": (flux_s / sigma) ** 0.25,
        "lower_atm_temp_k": (flux_1 / sigma) ** 0.25,
        "upper_atm_temp_k": (flux_2 / sigma) ** 0.25,
    }


def infinite_well_quantum(
    *,
    quantum_n: int = 1,
    well_length_m: float = 1.0e-9,
    mass_kg: float = M_ELECTRON,
) -> dict[str, float]:
    """1D infinite square well energy level En, <x> = L/2, and position variance."""
    n = _positive_int(quantum_n, "quantum_n")
    length = _finite(well_length_m, "well_length_m", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    energy_j = (n * n * H_PLANCK * H_PLANCK) / (8.0 * m * length * length)
    var_x = length * length * (1.0 / 12.0 - 1.0 / (2.0 * (n * math.pi) ** 2))
    return {
        "energy_j": energy_j,
        "energy_ev": energy_j / E_CHARGE,
        "mean_x_m": 0.5 * length,
        "std_x_m": math.sqrt(var_x),
    }


def rc_filter_frequency_response(
    *,
    resistance_ohm: float = 1000.0,
    capacitance_f: float = 1.0e-6,
    omega_rad_s: float = 1000.0,
) -> dict[str, float]:
    """First-order RC low-pass cutoff omega_c, gain |H(w)|, and phase lag."""
    r = _finite(resistance_ohm, "resistance_ohm", positive=True)
    c = _finite(capacitance_f, "capacitance_f", positive=True)
    w = _finite(omega_rad_s, "omega_rad_s", nonnegative=True)
    tau = r * c
    wc = 1.0 / tau
    gain = 1.0 / math.hypot(1.0, w * tau)
    phase = -math.atan(w * tau)
    return {
        "cutoff_omega_rad_s": wc,
        "gain": gain,
        "phase_rad": phase,
    }


def buffer_capacity_henderson(
    *,
    total_acid_mol_l: float = 0.1,
    ka: float = 1.8e-5,
    ph: float = 4.7447274948966935,
) -> dict[str, float]:
    """Van Slyke buffer capacity beta (mol/L per pH unit) at given pH."""
    c_tot = _finite(total_acid_mol_l, "total_acid_mol_l", positive=True)
    ka_val = _finite(ka, "ka", positive=True)
    ph_val = _finite(ph, "ph", nonnegative=True)
    if ph_val > 14.0:
        raise ValueError("ph must be <= 14.0")
    h = 10.0 ** (-ph_val)
    oh = 1.0e-14 / h
    beta = math.log(10.0) * ((c_tot * ka_val * h) / ((ka_val + h) ** 2) + h + oh)
    beta_max = math.log(10.0) * (0.25 * c_tot)
    return {
        "buffer_capacity_mol_l": beta,
        "max_intrinsic_beta_mol_l": beta_max,
        "pka": -math.log10(ka_val),
    }


def neural_cable_attenuation(
    distance_cm: float = 0.2,
    *,
    r_m_ohm_cm2: float = 10000.0,
    r_i_ohm_cm: float = 100.0,
    radius_cm: float = 0.005,
    c_m_f_per_cm2: float = 1.0e-6,
    v0_mv: float = 20.0,
) -> dict[str, float]:
    """Passive neural cable space constant lambda, time constant tau_m, and V(x)."""
    x = _finite(distance_cm, "distance_cm", nonnegative=True)
    rm = _finite(r_m_ohm_cm2, "r_m_ohm_cm2", positive=True)
    ri = _finite(r_i_ohm_cm, "r_i_ohm_cm", positive=True)
    rad = _finite(radius_cm, "radius_cm", positive=True)
    cm = _finite(c_m_f_per_cm2, "c_m_f_per_cm2", positive=True)
    v0 = _finite(v0_mv, "v0_mv")

    lam_cm = math.sqrt((rm * rad) / (2.0 * ri))
    tau_s = rm * cm
    vx = v0 * math.exp(-x / lam_cm)
    return {
        "space_constant_cm": lam_cm,
        "time_constant_s": tau_s,
        "voltage_mv": vx,
    }


def saturable_pk_michaelis(
    target_conc_mg_l: float = 5.0,
    *,
    c0_mg_l: float = 20.0,
    v_max_mg_l_h: float = 4.0,
    km_mg_l: float = 5.0,
) -> dict[str, float]:
    """Closed-form time t(C) for Michaelis-Menten saturable elimination."""
    c_end = _finite(target_conc_mg_l, "target_conc_mg_l", positive=True)
    c0 = _finite(c0_mg_l, "c0_mg_l", positive=True)
    if c_end > c0:
        raise ValueError("target_conc_mg_l must be <= c0_mg_l")
    vmax = _finite(v_max_mg_l_h, "v_max_mg_l_h", positive=True)
    km = _finite(km_mg_l, "km_mg_l", positive=True)
    t_h = ((c0 - c_end) + km * math.log(c0 / c_end)) / vmax
    t_half_h = (0.5 * c0 + km * math.log(2.0)) / vmax
    return {
        "time_to_target_h": t_h,
        "initial_half_life_h": t_half_h,
    }


def ekman_spiral_transport(
    *,
    wind_stress_pa: float = 0.1,
    eddy_viscosity_m2_s: float = 0.02,
    latitude_deg: float = 35.0,
    water_density_kg_m3: float = 1025.0,
) -> dict[str, float]:
    """Ekman layer depth De, surface speed V0, and cross-wind mass transport Me."""
    tau0 = _finite(wind_stress_pa, "wind_stress_pa", nonnegative=True)
    az = _finite(eddy_viscosity_m2_s, "eddy_viscosity_m2_s", positive=True)
    lat = _finite(latitude_deg, "latitude_deg")
    if abs(lat) > 90.0 or lat == 0.0:
        raise ValueError("latitude_deg must be non-zero in [-90, 90]")
    rho = _finite(water_density_kg_m3, "water_density_kg_m3", positive=True)

    f = abs(2.0 * 7.2921159e-5 * math.sin(math.radians(lat)))
    d_e = math.pi * math.sqrt((2.0 * az) / f)
    v0 = tau0 / (rho * math.sqrt(az * f))
    m_e = tau0 / f
    return {
        "ekman_depth_m": d_e,
        "surface_speed_mps": v0,
        "ekman_mass_transport_kg_m_s": m_e,
    }


def planck_blackbody_radiation(
    *,
    temperature_k: float = 5778.0,
    wavelength_m: float = 5.0e-7,
) -> dict[str, float]:
    """Wien's peak wavelength, Stefan-Boltzmann exitance, and Planck spectral radiance."""
    temp = _finite(temperature_k, "temperature_k", positive=True)
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    k_b = 1.380649e-23
    sigma = 5.670374419e-8
    wien_b = 2.897771955e-3
    exponent = (H_PLANCK * C_LIGHT) / (lam * k_b * temp)
    if exponent > 700.0:
        b_lam = 0.0
    else:
        b_lam = (2.0 * H_PLANCK * C_LIGHT * C_LIGHT) / ((lam**5) * math.expm1(exponent))
    return {
        "wien_peak_wavelength_m": wien_b / temp,
        "total_exitance_w_m2": sigma * (temp**4),
        "spectral_radiance_w_m3_sr": b_lam,
    }


def torricelli_tank_drain(
    *,
    tank_area_m2: float = 1.0,
    orifice_area_m2: float = 0.01,
    initial_height_m: float = 2.0,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Torricelli efflux speed and complete tank drain time."""
    a_tank = _finite(tank_area_m2, "tank_area_m2", positive=True)
    a_orif = _finite(orifice_area_m2, "orifice_area_m2", positive=True)
    if a_orif > a_tank:
        raise ValueError("orifice_area_m2 must be <= tank_area_m2")
    h0 = _finite(initial_height_m, "initial_height_m", nonnegative=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    v_efflux = math.sqrt(2.0 * g * h0)
    t_drain = (a_tank / a_orif) * math.sqrt((2.0 * h0) / g) if h0 > 0.0 else 0.0
    return {
        "initial_efflux_speed_mps": v_efflux,
        "drain_time_s": t_drain,
    }


def gas_dissociation_kp(
    *,
    total_pressure_atm: float = 1.0,
    kp_atm: float = 0.141,
) -> dict[str, float]:
    """Equilibrium dissociation degree alpha and partial pressures for A2(g) <-> 2 A(g)."""
    p_tot = _finite(total_pressure_atm, "total_pressure_atm", positive=True)
    kp = _finite(kp_atm, "kp_atm", nonnegative=True)
    alpha = math.sqrt(kp / (kp + 4.0 * p_tot)) if kp > 0.0 else 0.0
    p_a2 = ((1.0 - alpha) / (1.0 + alpha)) * p_tot
    p_a = ((2.0 * alpha) / (1.0 + alpha)) * p_tot
    return {
        "dissociation_degree": alpha,
        "p_reactant_atm": p_a2,
        "p_product_atm": p_a,
    }


def generalized_enzyme_inhibition(
    *,
    substrate_mm: float = 5.0,
    inhibitor_mm: float = 2.0,
    vmax_mm_s: float = 10.0,
    km_mm: float = 2.0,
    ki_competitive_mm: float = 2.0,
    ki_uncompetitive_mm: float = 4.0,
) -> dict[str, float]:
    """Mixed (competitive + uncompetitive) Michaelis-Menten apparent parameters and rate."""
    s = _finite(substrate_mm, "substrate_mm", nonnegative=True)
    inh = _finite(inhibitor_mm, "inhibitor_mm", nonnegative=True)
    vmax = _finite(vmax_mm_s, "vmax_mm_s", positive=True)
    km = _finite(km_mm, "km_mm", positive=True)
    ki = _finite(ki_competitive_mm, "ki_competitive_mm", positive=True)
    kip = _finite(ki_uncompetitive_mm, "ki_uncompetitive_mm", positive=True)

    alpha = 1.0 + inh / ki
    alpha_p = 1.0 + inh / kip
    vmax_app = vmax / alpha_p
    km_app = km * (alpha / alpha_p)
    rate = (vmax * s) / (alpha * km + alpha_p * s) if s > 0.0 else 0.0
    return {
        "apparent_vmax_mm_s": vmax_app,
        "apparent_km_mm": km_app,
        "initial_rate_mm_s": rate,
    }


def morphogen_gradient_french_flag(
    position_um: float = 50.0,
    *,
    c0_nm: float = 100.0,
    diffusion_um2_s: float = 25.0,
    decay_rate_per_s: float = 0.01,
    threshold_nm: float = 20.0,
) -> dict[str, float]:
    """Steady-state reaction-diffusion morphogen gradient c(x) and French-flag boundary."""
    x = _finite(position_um, "position_um", nonnegative=True)
    c0 = _finite(c0_nm, "c0_nm", positive=True)
    diff = _finite(diffusion_um2_s, "diffusion_um2_s", positive=True)
    k_dec = _finite(decay_rate_per_s, "decay_rate_per_s", positive=True)
    c_th = _finite(threshold_nm, "threshold_nm", positive=True)
    if c_th > c0:
        raise ValueError("threshold_nm must be <= c0_nm")

    lam = math.sqrt(diff / k_dec)
    conc = c0 * math.exp(-x / lam)
    x_th = lam * math.log(c0 / c_th)
    return {
        "decay_length_um": lam,
        "concentration_nm": conc,
        "threshold_position_um": x_th,
    }


def crustal_geotherm_radiogenic(
    depth_m: float = 20000.0,
    *,
    surface_temp_k: float = 288.0,
    surface_heat_flow_w_m2: float = 0.065,
    radiogenic_heat_w_m3: float = 1.5e-6,
    conductivity_w_m_k: float = 2.5,
) -> dict[str, float]:
    """Steady-state 1D radiogenic crustal geotherm T(z) and heat flux q(z)."""
    z = _finite(depth_m, "depth_m", nonnegative=True)
    t0 = _finite(surface_temp_k, "surface_temp_k", positive=True)
    q0 = _finite(surface_heat_flow_w_m2, "surface_heat_flow_w_m2", nonnegative=True)
    h_rad = _finite(radiogenic_heat_w_m3, "radiogenic_heat_w_m3", nonnegative=True)
    k_th = _finite(conductivity_w_m_k, "conductivity_w_m_k", positive=True)

    temp_z = t0 + (q0 / k_th) * z - (h_rad / (2.0 * k_th)) * z * z
    flux_z = q0 - h_rad * z
    return {
        "temperature_k": temp_z,
        "heat_flux_w_m2": flux_z,
    }


def couette_viscous_flow(
    *,
    plate_speed_mps: float = 1.0,
    gap_height_m: float = 0.01,
    viscosity_pa_s: float = 0.001,
) -> dict[str, float]:
    """Steady planar Couette shear stress, volume flux per unit width, and dissipation."""
    u_top = _finite(plate_speed_mps, "plate_speed_mps", nonnegative=True)
    h = _finite(gap_height_m, "gap_height_m", positive=True)
    mu = _finite(viscosity_pa_s, "viscosity_pa_s", positive=True)
    shear_stress = mu * (u_top / h)
    flux = 0.5 * u_top * h
    dissipation = shear_stress * u_top
    return {
        "shear_stress_pa": shear_stress,
        "volume_flux_m2_s": flux,
        "dissipation_w_m2": dissipation,
    }


def diffraction_grating_orders(
    *,
    grating_pitch_m: float = 2.0e-6,
    wavelength_m: float = 5.0e-7,
    num_slits: int = 1000,
    order_m: int = 2,
) -> dict[str, float]:
    """Diffraction grating m-th order angle, resolving power m*N, and max order."""
    d = _finite(grating_pitch_m, "grating_pitch_m", positive=True)
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    n_slits = _positive_int(num_slits, "num_slits")
    m = _positive_int(order_m, "order_m")
    sin_theta = (m * lam) / d
    if sin_theta >= 1.0:
        raise ValueError("order_m * wavelength_m must be < grating_pitch_m")
    return {
        "diffraction_angle_rad": math.asin(sin_theta),
        "resolving_power": float(m * n_slits),
        "max_observable_order": float(int(d / lam)),
    }


def diatomic_harmonic_vibrations(
    *,
    mass1_amu: float = 1.007825,
    mass2_amu: float = 34.96885,
    spring_k_n_per_m: float = 516.0,
) -> dict[str, float]:
    """Diatomic reduced mass, fundamental vibrational frequency, and zero-point energy."""
    m1 = _finite(mass1_amu, "mass1_amu", positive=True)
    m2 = _finite(mass2_amu, "mass2_amu", positive=True)
    k = _finite(spring_k_n_per_m, "spring_k_n_per_m", positive=True)
    amu_kg = 1.66053906660e-27
    mu_kg = ((m1 * m2) / (m1 + m2)) * amu_kg
    omega = math.sqrt(k / mu_kg)
    freq_hz = omega / (2.0 * math.pi)
    zpe_j = 0.5 * H_PLANCK * freq_hz
    return {
        "reduced_mass_kg": mu_kg,
        "frequency_hz": freq_hz,
        "zero_point_energy_ev": zpe_j / E_CHARGE,
    }


def repeated_dosing_pk(
    *,
    dose_mg: float = 100.0,
    ke_per_h: float = 0.2,
    interval_h: float = 6.0,
) -> dict[str, float]:
    """Steady-state IV bolus repeated dosing peak, trough, mean, and accumulation ratio."""
    dose = _finite(dose_mg, "dose_mg", nonnegative=True)
    ke = _finite(ke_per_h, "ke_per_h", positive=True)
    tau = _finite(interval_h, "interval_h", positive=True)
    decay = math.exp(-ke * tau)
    r_acc = 1.0 / (1.0 - decay)
    c_max_ss = dose * r_acc
    c_min_ss = c_max_ss * decay
    c_avg_ss = dose / (ke * tau)
    return {
        "accumulation_ratio": r_acc,
        "steady_peak_mg": c_max_ss,
        "steady_trough_mg": c_min_ss,
        "steady_mean_mg": c_avg_ss,
    }


def wright_fisher_heterozygosity(
    generations: float = 50.0,
    *,
    effective_pop_ne: float = 100.0,
    h0: float = 0.5,
) -> dict[str, float]:
    """Wright-Fisher expected heterozygosity decay Ht and inbreeding coefficient Ft."""
    t = _finite(generations, "generations", nonnegative=True)
    ne = _finite(effective_pop_ne, "effective_pop_ne", positive=True)
    h_init = _finite(h0, "h0", positive=True)
    if h_init > 1.0:
        raise ValueError("h0 must be <= 1.0")
    if 2.0 * ne <= 1.0:
        raise ValueError("effective_pop_ne must be > 0.5")
    h_t = h_init * ((1.0 - 1.0 / (2.0 * ne)) ** t)
    return {
        "expected_heterozygosity": h_t,
        "inbreeding_coeff": 1.0 - h_t / h_init,
    }


def roche_limit_tidal(
    *,
    primary_radius_m: float = 5.8232e7,
    primary_density_kg_m3: float = 687.0,
    satellite_density_kg_m3: float = 1200.0,
) -> dict[str, float]:
    """Rigid and fluid Roche tidal disruption limits for a satellite."""
    r_p = _finite(primary_radius_m, "primary_radius_m", positive=True)
    rho_p = _finite(primary_density_kg_m3, "primary_density_kg_m3", positive=True)
    rho_s = _finite(satellite_density_kg_m3, "satellite_density_kg_m3", positive=True)
    ratio_cbrt = (rho_p / rho_s) ** (1.0 / 3.0)
    return {
        "rigid_roche_limit_m": 1.26 * r_p * ratio_cbrt,
        "fluid_roche_limit_m": 2.44 * r_p * ratio_cbrt,
    }


def radioactive_decay_chain(
    time_s: float = 100.0,
    *,
    parent_n0: float = 1000.0,
    lambda1_per_s: float = 0.02,
    lambda2_per_s: float = 0.01,
) -> dict[str, float]:
    """Bateman two-step radioactive decay chain (parent -> daughter -> stable)."""
    t = _finite(time_s, "time_s", nonnegative=True)
    n0 = _finite(parent_n0, "parent_n0", nonnegative=True)
    l1 = _finite(lambda1_per_s, "lambda1_per_s", positive=True)
    l2 = _finite(lambda2_per_s, "lambda2_per_s", positive=True)
    n1 = n0 * math.exp(-l1 * t)
    if abs(l1 - l2) <= 1e-12 * max(l1, l2):
        n2 = n0 * l1 * t * math.exp(-l1 * t)
        t_peak = 1.0 / l1
    else:
        n2 = n0 * (l1 / (l2 - l1)) * (math.exp(-l1 * t) - math.exp(-l2 * t))
        t_peak = math.log(l2 / l1) / (l2 - l1)
    n3 = n0 - n1 - n2
    return {
        "parent_n": n1,
        "daughter_n": n2,
        "stable_n": n3,
        "total_n": n1 + n2 + n3,
        "daughter_peak_time_s": t_peak,
    }


def bragg_xray_diffraction(
    *,
    plane_spacing_m: float = 2.82e-10,
    wavelength_m: float = 1.54e-10,
    order_n: int = 1,
) -> dict[str, float]:
    """Bragg X-ray diffraction angle, max order, and Duane-Hunt minimum tube voltage."""
    d = _finite(plane_spacing_m, "plane_spacing_m", positive=True)
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    n = _positive_int(order_n, "order_n")
    sin_theta = (n * lam) / (2.0 * d)
    if sin_theta > 1.0:
        raise ValueError("order_n * wavelength_m must be <= 2 * plane_spacing_m")
    min_tube_voltage_v = (H_PLANCK * C_LIGHT) / (E_CHARGE * lam)
    return {
        "bragg_angle_rad": math.asin(sin_theta),
        "max_order": float(int((2.0 * d) / lam)),
        "min_tube_voltage_v": min_tube_voltage_v,
    }


def donnan_membrane_equilibrium(
    *,
    macromolecule_charge_z: float = -10.0,
    macromolecule_conc_m: float = 0.005,
    salt_conc_side2_m: float = 0.1,
    temperature_k: float = 310.0,
) -> dict[str, float]:
    """Gibbs-Donnan membrane equilibrium, Nernst potential, and colloid osmotic excess."""
    z = _finite(macromolecule_charge_z, "macromolecule_charge_z")
    p = _finite(macromolecule_conc_m, "macromolecule_conc_m", nonnegative=True)
    c2 = _finite(salt_conc_side2_m, "salt_conc_side2_m", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    zp = z * p
    na1 = 0.5 * (-zp + math.sqrt(zp * zp + 4.0 * c2 * c2))
    cl1 = na1 + zp
    r_donnan = na1 / c2
    faraday = 96485.33212
    membrane_potential_v = -(R_GAS * temp / faraday) * math.log(r_donnan)
    osmotic_excess_pa = (na1 + cl1 + p - 2.0 * c2) * R_GAS * temp * 1000.0
    return {
        "na_side1_m": na1,
        "cl_side1_m": cl1,
        "donnan_ratio": r_donnan,
        "membrane_potential_v": membrane_potential_v,
        "osmotic_excess_pa": osmotic_excess_pa,
    }


def lotka_volterra_competition(
    *,
    r1: float = 0.5,
    k1: float = 100.0,
    alpha12: float = 0.6,
    r2: float = 0.4,
    k2: float = 120.0,
    alpha21: float = 0.5,
) -> dict[str, float]:
    """Two-species Lotka-Volterra competition interior equilibrium and coexistence margins."""
    _finite(r1, "r1", positive=True)
    k1_v = _finite(k1, "k1", positive=True)
    a12 = _finite(alpha12, "alpha12", positive=True)
    _finite(r2, "r2", positive=True)
    k2_v = _finite(k2, "k2", positive=True)
    a21 = _finite(alpha21, "alpha21", positive=True)
    denom = 1.0 - a12 * a21
    if abs(denom) <= 1e-12:
        n1_star = 0.0
        n2_star = 0.0
    else:
        n1_star = (k1_v - a12 * k2_v) / denom
        n2_star = (k2_v - a21 * k1_v) / denom
    coexist = 1.0 if (denom > 0.0 and n1_star > 0.0 and n2_star > 0.0) else 0.0
    return {
        "eq_n1": n1_star,
        "eq_n2": n2_star,
        "coexistence_feasible": coexist,
        "isocline_margin_1": k1_v / a12 - k2_v,
        "isocline_margin_2": k2_v / a21 - k1_v,
    }


def jukes_cantor_evolution(
    time_myr: float = 20.0,
    *,
    rate_per_myr: float = 0.01,
) -> dict[str, float]:
    """Jukes-Cantor nucleotide substitution probability and corrected genetic distance."""
    t = _finite(time_myr, "time_myr", nonnegative=True)
    mu = _finite(rate_per_myr, "rate_per_myr", positive=True)
    p_diff = 0.75 * (1.0 - math.exp(-(4.0 / 3.0) * mu * t))
    p_same = 1.0 - p_diff
    jc_dist = -0.75 * math.log(1.0 - (4.0 / 3.0) * p_diff)
    return {
        "p_diff": p_diff,
        "p_same": p_same,
        "jukes_cantor_distance": jc_dist,
    }


def magnetic_rail_braking(
    time_s: float = 2.0,
    *,
    mass_kg: float = 0.2,
    length_m: float = 0.5,
    resistance_ohm: float = 0.4,
    magnetic_field_t: float = 0.8,
    incline_deg: float = 30.0,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Eddy-current magnetic braking on inclined frictionless conducting rails."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    l_m = _finite(length_m, "length_m", positive=True)
    r_ohm = _finite(resistance_ohm, "resistance_ohm", positive=True)
    b = _finite(magnetic_field_t, "magnetic_field_t", positive=True)
    ang = _finite(incline_deg, "incline_deg", positive=True)
    if ang > 90.0:
        raise ValueError("incline_deg must be <= 90")
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    theta = math.radians(ang)
    tau_s = (m * r_ohm) / (b * b * l_m * l_m)
    v_term = (m * g * math.sin(theta) * r_ohm) / (b * b * l_m * l_m)
    v_t = v_term * (1.0 - math.exp(-t / tau_s))
    current = (b * l_m * v_t) / r_ohm
    return {
        "terminal_speed_mps": v_term,
        "tau_s": tau_s,
        "speed_mps": v_t,
        "induced_current_a": current,
        "joule_power_w": current * current * r_ohm,
    }


def damped_harmonic_oscillator(
    time_s: float = 2.0,
    *,
    mass_kg: float = 1.0,
    spring_k_n_per_m: float = 16.0,
    damping_c_n_s_m: float = 0.8,
    x0_m: float = 0.1,
    v0_mps: float = 0.0,
) -> dict[str, float]:
    """Damped harmonic oscillator across underdamped, critically damped, and overdamped regimes."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    k = _finite(spring_k_n_per_m, "spring_k_n_per_m", positive=True)
    c = _finite(damping_c_n_s_m, "damping_c_n_s_m", nonnegative=True)
    x0 = _finite(x0_m, "x0_m")
    v0 = _finite(v0_mps, "v0_mps")
    omega0 = math.sqrt(k / m)
    gamma = c / (2.0 * m)
    zeta = gamma / omega0
    if abs(zeta - 1.0) <= 1e-12:
        exp_t = math.exp(-gamma * t)
        b_coef = v0 + gamma * x0
        x = (x0 + b_coef * t) * exp_t
        v = (b_coef - gamma * (x0 + b_coef * t)) * exp_t
    elif zeta < 1.0:
        omega_d = omega0 * math.sqrt(1.0 - zeta * zeta)
        exp_t = math.exp(-gamma * t)
        a_coef = x0
        b_coef = (v0 + gamma * x0) / omega_d
        cos_t = math.cos(omega_d * t)
        sin_t = math.sin(omega_d * t)
        x = exp_t * (a_coef * cos_t + b_coef * sin_t)
        v = exp_t * ((b_coef * omega_d - gamma * a_coef) * cos_t - (a_coef * omega_d + gamma * b_coef) * sin_t)
    else:
        s_term = omega0 * math.sqrt(zeta * zeta - 1.0)
        r1 = -gamma + s_term
        r2 = -gamma - s_term
        c1 = (v0 - r2 * x0) / (r1 - r2)
        c2 = x0 - c1
        e1 = math.exp(r1 * t)
        e2 = math.exp(r2 * t)
        x = c1 * e1 + c2 * e2
        v = c1 * r1 * e1 + c2 * r2 * e2
    energy = 0.5 * m * v * v + 0.5 * k * x * x
    return {
        "position_m": x,
        "velocity_mps": v,
        "damping_ratio_zeta": zeta,
        "mechanical_energy_j": energy,
    }


def stefan_boltzmann_cooling(
    *,
    temp_initial_k: float = 1000.0,
    temp_target_k: float = 500.0,
    temp_env_k: float = 300.0,
    heat_capacity_j_k: float = 100.0,
    area_m2: float = 0.05,
    emissivity: float = 1.0,
) -> dict[str, float]:
    """Exact cooling time for nonlinear T^4 Stefan-Boltzmann radiative heat loss."""
    t0 = _finite(temp_initial_k, "temp_initial_k", positive=True)
    t_target = _finite(temp_target_k, "temp_target_k", positive=True)
    t_env = _finite(temp_env_k, "temp_env_k", nonnegative=True)
    c_th = _finite(heat_capacity_j_k, "heat_capacity_j_k", positive=True)
    area = _finite(area_m2, "area_m2", positive=True)
    eps = _finite(emissivity, "emissivity", positive=True)
    if eps > 1.0:
        raise ValueError("emissivity must be <= 1.0")
    if t0 <= t_target or t_target <= t_env:
        raise ValueError("must satisfy temp_initial_k > temp_target_k > temp_env_k")
    sigma = 5.670374419e-8
    k_rad = eps * sigma * area
    if t_env == 0.0:
        cooling_time = (c_th / (3.0 * k_rad)) * ((t_target ** -3) - (t0 ** -3))
    else:
        log_term = math.log(((t_target + t_env) * (t0 - t_env)) / ((t_target - t_env) * (t0 + t_env)))
        atan_term = 2.0 * (math.atan(t0 / t_env) - math.atan(t_target / t_env))
        cooling_time = (c_th / (4.0 * k_rad * (t_env ** 3))) * (log_term + atan_term)
    return {
        "cooling_time_s": cooling_time,
        "initial_power_w": k_rad * (t0 ** 4 - t_env ** 4),
        "target_power_w": k_rad * (t_target ** 4 - t_env ** 4),
    }


def doppler_acoustic_shift(
    *,
    source_freq_hz: float = 440.0,
    wave_speed_mps: float = 340.0,
    source_speed_mps: float = 30.0,
    observer_speed_mps: float = 20.0,
) -> dict[str, float]:
    """Classical acoustic Doppler shift for moving source and observer (positive = approaching)."""
    f0 = _finite(source_freq_hz, "source_freq_hz", positive=True)
    c = _finite(wave_speed_mps, "wave_speed_mps", positive=True)
    vs = _finite(source_speed_mps, "source_speed_mps")
    vo = _finite(observer_speed_mps, "observer_speed_mps")
    if vs >= c:
        raise ValueError("source_speed_mps must be < wave_speed_mps")
    if vo <= -c:
        raise ValueError("observer_speed_mps must be > -wave_speed_mps")
    f_obs = f0 * ((c + vo) / (c - vs))
    lam_obs = (c - vs) / f0
    return {
        "observed_freq_hz": f_obs,
        "observed_wavelength_m": lam_obs,
        "beat_freq_hz": abs(f_obs - f0),
    }


def chemostat_monod_growth(
    *,
    dilution_rate_per_h: float = 0.2,
    mu_max_per_h: float = 0.5,
    ks_g_l: float = 0.1,
    s_in_g_l: float = 2.0,
    yield_x_s: float = 0.4,
) -> dict[str, float]:
    """Continuous chemostat bioreactor steady state with Monod growth and washout threshold."""
    d_rate = _finite(dilution_rate_per_h, "dilution_rate_per_h", nonnegative=True)
    mu_max = _finite(mu_max_per_h, "mu_max_per_h", positive=True)
    ks = _finite(ks_g_l, "ks_g_l", positive=True)
    s_in = _finite(s_in_g_l, "s_in_g_l", positive=True)
    y_xs = _finite(yield_x_s, "yield_x_s", positive=True)
    d_washout = (mu_max * s_in) / (ks + s_in)
    if d_rate >= d_washout:
        s_star = s_in
        x_star = 0.0
    else:
        s_star = (ks * d_rate) / (mu_max - d_rate)
        x_star = y_xs * (s_in - s_star)
    return {
        "steady_biomass_g_l": x_star,
        "steady_substrate_g_l": s_star,
        "washout_dilution_per_h": d_washout,
        "productivity_g_l_h": d_rate * x_star,
    }


def pcr_amplification_kinetics(
    cycles: int = 25,
    *,
    n0_copies: float = 100.0,
    efficiency: float = 0.95,
    threshold_copies: float = 1.0e8,
) -> dict[str, float]:
    """Exponential-phase PCR amplification copies and quantification cycle (Ct)."""
    n_cyc = _positive_int(cycles, "cycles")
    n0 = _finite(n0_copies, "n0_copies", positive=True)
    eff = _finite(efficiency, "efficiency", positive=True)
    if eff > 1.0:
        raise ValueError("efficiency must be <= 1.0")
    thresh = _finite(threshold_copies, "threshold_copies", positive=True)
    if thresh < n0:
        raise ValueError("threshold_copies must be >= n0_copies")
    copies = n0 * ((1.0 + eff) ** n_cyc)
    ct = math.log(thresh / n0) / math.log(1.0 + eff)
    return {
        "exponential_copies": copies,
        "ct_cycle": ct,
        "amplification_factor": copies / n0,
    }


def hydrostatic_barometric_atmosphere(
    altitude_m: float = 5000.0,
    *,
    surface_pressure_pa: float = 101325.0,
    surface_temp_k: float = 288.15,
    lapse_rate_k_per_m: float = 0.0065,
    molar_mass_kg_mol: float = 0.0289644,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Hydrostatic polytropic/isothermal barometric atmosphere pressure, density, and scale height."""
    z = _finite(altitude_m, "altitude_m", nonnegative=True)
    p0 = _finite(surface_pressure_pa, "surface_pressure_pa", positive=True)
    t0 = _finite(surface_temp_k, "surface_temp_k", positive=True)
    gamma = _finite(lapse_rate_k_per_m, "lapse_rate_k_per_m", nonnegative=True)
    m_air = _finite(molar_mass_kg_mol, "molar_mass_kg_mol", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    scale_height = (R_GAS * t0) / (m_air * g)
    temp_z = t0 - gamma * z
    if temp_z <= 0.0:
        raise ValueError("altitude_m exceeds polytropic atmosphere top (T <= 0 K)")
    if gamma == 0.0:
        p_z = p0 * math.exp(-z / scale_height)
    else:
        exponent = (m_air * g) / (R_GAS * gamma)
        p_z = p0 * ((temp_z / t0) ** exponent)
    rho_z = (p_z * m_air) / (R_GAS * temp_z)
    return {
        "pressure_pa": p_z,
        "density_kg_m3": rho_z,
        "temperature_k": temp_z,
        "scale_height_m": scale_height,
    }


def brewster_fresnel_optics(
    *,
    n1: float = 1.0,
    n2: float = 1.5,
    incidence_deg: float = 56.309932474020215,
) -> dict[str, float]:
    """Brewster angle and Fresnel s/p-polarized power reflectance at a dielectric interface."""
    n1_v = _finite(n1, "n1", positive=True)
    n2_v = _finite(n2, "n2", positive=True)
    ang_deg = _finite(incidence_deg, "incidence_deg", nonnegative=True)
    if ang_deg >= 90.0:
        raise ValueError("incidence_deg must be < 90")
    theta_i = math.radians(ang_deg)
    sin_t = (n1_v / n2_v) * math.sin(theta_i)
    if sin_t >= 1.0:
        raise ValueError("total internal reflection exceeded")
    theta_t = math.asin(sin_t)
    cos_i = math.cos(theta_i)
    cos_t = math.cos(theta_t)
    rs = ((n1_v * cos_i - n2_v * cos_t) / (n1_v * cos_i + n2_v * cos_t)) ** 2
    rp = ((n1_v * cos_t - n2_v * cos_i) / (n1_v * cos_t + n2_v * cos_i)) ** 2
    return {
        "brewster_angle_rad": math.atan(n2_v / n1_v),
        "transmitted_angle_rad": theta_t,
        "reflectance_s": rs,
        "reflectance_p": rp,
        "transmittance_p": 1.0 - rp,
    }


def bernoulli_venturi_flow(
    *,
    diameter1_m: float = 0.1,
    diameter2_m: float = 0.05,
    velocity1_mps: float = 1.5,
    fluid_density_kg_m3: float = 1000.0,
) -> dict[str, float]:
    """Steady incompressible Venturi constriction velocity, flow rate, and pressure drop."""
    d1 = _finite(diameter1_m, "diameter1_m", positive=True)
    d2 = _finite(diameter2_m, "diameter2_m", positive=True)
    v1 = _finite(velocity1_mps, "velocity1_mps", nonnegative=True)
    rho = _finite(fluid_density_kg_m3, "fluid_density_kg_m3", positive=True)
    a1 = math.pi * (0.5 * d1) ** 2
    a2 = math.pi * (0.5 * d2) ** 2
    v2 = v1 * (a1 / a2)
    dp = 0.5 * rho * (v2 * v2 - v1 * v1)
    return {
        "velocity2_mps": v2,
        "volume_flow_m3_s": a1 * v1,
        "dynamic_pressure_drop_pa": dp,
    }


def relativistic_muon_decay(
    *,
    altitude_m: float = 10000.0,
    beta: float = 0.995,
    proper_lifetime_s: float = 2.19698e-6,
) -> dict[str, float]:
    """Relativistic time dilation and atmospheric muon survival fraction vs classical limit."""
    alt = _finite(altitude_m, "altitude_m", nonnegative=True)
    b = _finite(beta, "beta", positive=True)
    if b >= 1.0:
        raise ValueError("beta must be < 1.0")
    tau0 = _finite(proper_lifetime_s, "proper_lifetime_s", positive=True)
    gamma = 1.0 / math.sqrt(1.0 - b * b)
    dilated_tau = gamma * tau0
    t_travel = alt / (b * C_LIGHT)
    return {
        "lorentz_gamma": gamma,
        "dilated_lifetime_s": dilated_tau,
        "survival_fraction_rel": math.exp(-t_travel / dilated_tau),
        "survival_fraction_classical": math.exp(-t_travel / tau0),
    }


def butler_volmer_kinetics(
    *,
    exchange_current_a_m2: float = 1.0,
    alpha_transfer: float = 0.5,
    n_electrons: int = 1,
    overpotential_v: float = 0.1,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """Butler-Volmer electrochemical electrode anodic, cathodic, and net current density."""
    j0 = _finite(exchange_current_a_m2, "exchange_current_a_m2", positive=True)
    alpha = _finite(alpha_transfer, "alpha_transfer", positive=True)
    if alpha >= 1.0:
        raise ValueError("alpha_transfer must be < 1.0")
    n_e = _positive_int(n_electrons, "n_electrons")
    eta = _finite(overpotential_v, "overpotential_v")
    temp = _finite(temperature_k, "temperature_k", positive=True)
    faraday = 96485.33212
    f_rt = (n_e * faraday) / (R_GAS * temp)
    j_anodic = j0 * math.exp(alpha * f_rt * eta)
    j_cathodic = j0 * math.exp(-(1.0 - alpha) * f_rt * eta)
    return {
        "anodic_current_a_m2": j_anodic,
        "cathodic_current_a_m2": j_cathodic,
        "net_current_a_m2": j_anodic - j_cathodic,
    }


def central_dogma_expression(
    *,
    transcription_rate_per_s: float = 0.05,
    mrna_decay_per_s: float = 0.002,
    translation_rate_per_s: float = 0.1,
    protein_decay_per_s: float = 0.0005,
) -> dict[str, float]:
    """Two-stage central dogma steady-state mRNA, protein, translational burst, and Fano factor."""
    km = _finite(transcription_rate_per_s, "transcription_rate_per_s", nonnegative=True)
    gm = _finite(mrna_decay_per_s, "mrna_decay_per_s", positive=True)
    kp = _finite(translation_rate_per_s, "translation_rate_per_s", nonnegative=True)
    gp = _finite(protein_decay_per_s, "protein_decay_per_s", positive=True)
    mrna_ss = km / gm
    protein_ss = (kp * mrna_ss) / gp
    burst = kp / gm
    fano = 1.0 + burst / (1.0 + gp / gm)
    return {
        "mrna_steady_state": mrna_ss,
        "protein_steady_state": protein_ss,
        "translational_burst_size": burst,
        "protein_fano_factor": fano,
    }


def omori_seismic_epicenter(
    *,
    vp_mps: float = 6500.0,
    vs_mps: float = 3700.0,
    ps_lag_s: float = 12.0,
) -> dict[str, float]:
    """Omori P/S-wave epicenter distance and travel times."""
    vp = _finite(vp_mps, "vp_mps", positive=True)
    vs = _finite(vs_mps, "vs_mps", positive=True)
    if vp <= vs:
        raise ValueError("vp_mps must be > vs_mps")
    lag = _finite(ps_lag_s, "ps_lag_s", nonnegative=True)
    omori_k = (vp * vs) / (vp - vs)
    dist = omori_k * lag
    return {
        "omori_coeff_mps": omori_k,
        "epicenter_distance_m": dist,
        "p_travel_time_s": dist / vp,
        "s_travel_time_s": dist / vs,
    }


def acoustic_pipe_resonance(
    *,
    pipe_length_m: float = 0.85,
    pipe_radius_m: float = 0.02,
    wave_speed_mps: float = 340.0,
    harmonic_k: int = 1,
    closed_one_end: bool = True,
) -> dict[str, float]:
    """Standing acoustic wave resonance frequency and wavelength with open-end correction."""
    length_m = _finite(pipe_length_m, "pipe_length_m", positive=True)
    radius_m = _finite(pipe_radius_m, "pipe_radius_m", nonnegative=True)
    c_sound = _finite(wave_speed_mps, "wave_speed_mps", positive=True)
    k = _positive_int(harmonic_k, "harmonic_k")
    n_open = 1.0 if closed_one_end else 2.0
    l_eff = length_m + n_open * 0.6 * radius_m
    if closed_one_end:
        mode_n = float(2 * k - 1)
        wavelength_m = (4.0 * l_eff) / mode_n
    else:
        mode_n = float(k)
        wavelength_m = (2.0 * l_eff) / mode_n
    return {
        "effective_length_m": l_eff,
        "wavelength_m": wavelength_m,
        "frequency_hz": c_sound / wavelength_m,
    }


def em_skin_depth(
    *,
    frequency_hz: float = 1.0e6,
    conductivity_s_m: float = 5.96e7,
    relative_permeability: float = 1.0,
) -> dict[str, float]:
    """Electromagnetic skin depth, surface resistance, and phase velocity in a conductor."""
    freq = _finite(frequency_hz, "frequency_hz", positive=True)
    sigma = _finite(conductivity_s_m, "conductivity_s_m", positive=True)
    mu_r = _finite(relative_permeability, "relative_permeability", positive=True)
    mu = mu_r * 4.0e-7 * math.pi
    omega = 2.0 * math.pi * freq
    delta = math.sqrt(2.0 / (omega * mu * sigma))
    return {
        "skin_depth_m": delta,
        "surface_resistance_ohm": 1.0 / (sigma * delta),
        "phase_velocity_mps": omega * delta,
    }


def quantum_barrier_tunneling(
    *,
    particle_energy_ev: float = 2.0,
    barrier_height_ev: float = 5.0,
    barrier_width_m: float = 5.0e-10,
    particle_mass_kg: float = M_ELECTRON,
) -> dict[str, float]:
    """Exact 1D rectangular potential barrier quantum tunneling transmission and reflection."""
    e_ev = _finite(particle_energy_ev, "particle_energy_ev", positive=True)
    v0_ev = _finite(barrier_height_ev, "barrier_height_ev", positive=True)
    if e_ev >= v0_ev:
        raise ValueError("particle_energy_ev must be < barrier_height_ev for tunneling")
    width_m = _finite(barrier_width_m, "barrier_width_m", positive=True)
    mass_kg = _finite(particle_mass_kg, "particle_mass_kg", positive=True)
    hbar = H_PLANCK / (2.0 * math.pi)
    kappa = math.sqrt(2.0 * mass_kg * (v0_ev - e_ev) * E_CHARGE) / hbar
    sinh_ka = math.sinh(kappa * width_m)
    denom = 1.0 + ((v0_ev * v0_ev) / (4.0 * e_ev * (v0_ev - e_ev))) * sinh_ka * sinh_ka
    trans = 1.0 / denom
    return {
        "kappa_per_m": kappa,
        "transmission_prob": trans,
        "reflection_prob": 1.0 - trans,
    }


def colligative_solution_properties(
    *,
    molality_mol_kg: float = 0.5,
    vant_hoff_i: float = 2.0,
    kf_k_kg_mol: float = 1.86,
    kb_k_kg_mol: float = 0.512,
    solvent_molar_mass_kg_mol: float = 0.01801528,
    pure_vapor_pressure_pa: float = 3169.0,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """Colligative freezing-point depression, boiling-point elevation, Raoult vapor pressure, and osmotic pressure."""
    m = _finite(molality_mol_kg, "molality_mol_kg", nonnegative=True)
    i_vh = _finite(vant_hoff_i, "vant_hoff_i", positive=True)
    kf = _finite(kf_k_kg_mol, "kf_k_kg_mol", nonnegative=True)
    kb = _finite(kb_k_kg_mol, "kb_k_kg_mol", nonnegative=True)
    m_solv = _finite(solvent_molar_mass_kg_mol, "solvent_molar_mass_kg_mol", positive=True)
    p0 = _finite(pure_vapor_pressure_pa, "pure_vapor_pressure_pa", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    n_solv = 1.0 / m_solv
    n_solute = i_vh * m
    x_solv = n_solv / (n_solv + n_solute)
    return {
        "freezing_depression_k": i_vh * kf * m,
        "boiling_elevation_k": i_vh * kb * m,
        "vapor_pressure_pa": x_solv * p0,
        "osmotic_pressure_pa": i_vh * m * R_GAS * temp * 1000.0,
    }


def cytokine_receptor_kinetics(
    *,
    ligand_nm: float = 10.0,
    k_on_per_nm_s: float = 1.0e-3,
    k_off_per_s: float = 0.01,
    k_int_per_s: float = 0.002,
    receptor_synthesis_nm_s: float = 0.01,
    receptor_deg_per_s: float = 0.001,
) -> dict[str, float]:
    """Steady-state cytokine-receptor binding, internalization, and apparent Kd."""
    lig = _finite(ligand_nm, "ligand_nm", nonnegative=True)
    kon = _finite(k_on_per_nm_s, "k_on_per_nm_s", positive=True)
    koff = _finite(k_off_per_s, "k_off_per_s", nonnegative=True)
    kint = _finite(k_int_per_s, "k_int_per_s", nonnegative=True)
    ksyn = _finite(receptor_synthesis_nm_s, "receptor_synthesis_nm_s", nonnegative=True)
    kdeg = _finite(receptor_deg_per_s, "receptor_deg_per_s", positive=True)
    if koff + kint <= 0.0:
        raise ValueError("k_off_per_s + k_int_per_s must be > 0")
    kd_app = (koff + kint) / kon
    r_free = ksyn / (kdeg + (kon * kint * lig) / (koff + kint))
    rl_ss = (kon * lig * r_free) / (koff + kint)
    total_r = r_free + rl_ss
    occ = rl_ss / total_r if total_r > 0.0 else 0.0
    return {
        "kd_apparent_nm": kd_app,
        "free_receptor_nm": r_free,
        "bound_complex_nm": rl_ss,
        "fractional_occupancy": occ,
    }


def allee_population_threshold(
    *,
    growth_rate_per_yr: float = 0.4,
    carrying_capacity_k: float = 1000.0,
    allee_threshold_a: float = 150.0,
    n0: float = 200.0,
) -> dict[str, float]:
    """Strong Allee-effect population growth rate, persistence indicator, and peak-growth density."""
    r = _finite(growth_rate_per_yr, "growth_rate_per_yr", positive=True)
    k_cap = _finite(carrying_capacity_k, "carrying_capacity_k", positive=True)
    a_thr = _finite(allee_threshold_a, "allee_threshold_a", positive=True)
    if a_thr >= k_cap:
        raise ValueError("allee_threshold_a must be < carrying_capacity_k")
    pop0 = _finite(n0, "n0", nonnegative=True)
    dn_dt = r * pop0 * (1.0 - pop0 / k_cap) * (pop0 / a_thr - 1.0)
    peak_n = (k_cap + a_thr + math.sqrt(k_cap * k_cap - k_cap * a_thr + a_thr * a_thr)) / 3.0
    return {
        "initial_rate_per_yr": dn_dt,
        "is_persistent": 1.0 if pop0 > a_thr else 0.0,
        "peak_growth_pop": peak_n,
    }


def dc_motor_back_emf(
    time_s: float = 0.5,
    *,
    applied_voltage_v: float = 12.0,
    resistance_ohm: float = 1.2,
    motor_constant_n_m_a: float = 0.2,
    rotor_inertia_kg_m2: float = 0.004,
    viscous_load_n_m_s: float = 0.01,
) -> dict[str, float]:
    """DC motor spin-up angular speed, back-EMF, steady-state current, and time constant."""
    t = _finite(time_s, "time_s", nonnegative=True)
    v_app = _finite(applied_voltage_v, "applied_voltage_v", nonnegative=True)
    r_ohm = _finite(resistance_ohm, "resistance_ohm", positive=True)
    k_em = _finite(motor_constant_n_m_a, "motor_constant_n_m_a", positive=True)
    j_rot = _finite(rotor_inertia_kg_m2, "rotor_inertia_kg_m2", positive=True)
    b_load = _finite(viscous_load_n_m_s, "viscous_load_n_m_s", nonnegative=True)
    denom = k_em * k_em + b_load * r_ohm
    tau_em = (j_rot * r_ohm) / denom
    omega_ss = (k_em * v_app) / denom
    omega_t = omega_ss * (1.0 - math.exp(-t / tau_em))
    back_emf = k_em * omega_t
    current = (v_app - back_emf) / r_ohm
    return {
        "tau_s": tau_em,
        "steady_angular_speed_rad_s": omega_ss,
        "angular_speed_rad_s": omega_t,
        "back_emf_v": back_emf,
        "armature_current_a": current,
    }


def fabry_perot_etalon(
    *,
    reflectivity: float = 0.9,
    cavity_spacing_m: float = 1.0e-3,
    refractive_index: float = 1.0,
    wavelength_m: float = 5.0e-7,
    incidence_deg: float = 0.0,
) -> dict[str, float]:
    """Fabry-Perot interferometer Airy transmission, finesse, and free spectral range."""
    refl = _finite(reflectivity, "reflectivity", positive=True)
    if refl >= 1.0:
        raise ValueError("reflectivity must be < 1.0")
    d = _finite(cavity_spacing_m, "cavity_spacing_m", positive=True)
    n_idx = _finite(refractive_index, "refractive_index", positive=True)
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    ang = _finite(incidence_deg, "incidence_deg", nonnegative=True)
    if ang >= 90.0:
        raise ValueError("incidence_deg must be < 90.0")
    cos_th = math.cos(math.radians(ang))
    f_coef = (4.0 * refl) / ((1.0 - refl) ** 2)
    finesse = (math.pi * math.sqrt(refl)) / (1.0 - refl)
    delta = (4.0 * math.pi * n_idx * d * cos_th) / lam
    trans = 1.0 / (1.0 + f_coef * (math.sin(0.5 * delta) ** 2))
    fsr_hz = C_LIGHT / (2.0 * n_idx * d * cos_th)
    return {
        "finesse": finesse,
        "transmission": trans,
        "reflectance": 1.0 - trans,
        "free_spectral_range_hz": fsr_hz,
    }


def vant_hoff_equilibrium(
    *,
    delta_h_j_mol: float = -45000.0,
    delta_s_j_mol_k: float = -120.0,
    temperature_k: float = 298.15,
    reaction_quotient_q: float = 1.0,
) -> dict[str, float]:
    """Gibbs free energy, Van 't Hoff equilibrium constant K_eq, and reaction driving force."""
    dh = _finite(delta_h_j_mol, "delta_h_j_mol")
    ds = _finite(delta_s_j_mol_k, "delta_s_j_mol_k")
    temp = _finite(temperature_k, "temperature_k", positive=True)
    q_val = _finite(reaction_quotient_q, "reaction_quotient_q", positive=True)
    dg0 = dh - temp * ds
    k_eq = math.exp(-dg0 / (R_GAS * temp))
    dg = dg0 + R_GAS * temp * math.log(q_val)
    return {
        "delta_g0_j_mol": dg0,
        "k_eq": k_eq,
        "delta_g_j_mol": dg,
    }


def genetic_map_recombination(
    *,
    map_distance_morgans: float = 0.25,
) -> dict[str, float]:
    """Haldane and Kosambi genetic map functions relating Morgan distance to recombination fraction."""
    d = _finite(map_distance_morgans, "map_distance_morgans", nonnegative=True)
    r_haldane = 0.5 * (1.0 - math.exp(-2.0 * d))
    r_kosambi = 0.5 * math.tanh(2.0 * d)
    return {
        "haldane_recomb_fraction": r_haldane,
        "kosambi_recomb_fraction": r_kosambi,
        "interference_diff": r_kosambi - r_haldane,
    }


def fick_cardiac_oxygen_uptake(
    *,
    cardiac_output_l_min: float = 5.0,
    arterial_o2_ml_l: float = 200.0,
    venous_o2_ml_l: float = 150.0,
    diffusing_capacity_ml_min_mmhg: float = 25.0,
    o2_solubility_ml_l_mmhg: float = 0.03,
) -> dict[str, float]:
    """Fick principle systemic O2 consumption, extraction ratio, and alveolar equilibration."""
    q_co = _finite(cardiac_output_l_min, "cardiac_output_l_min", positive=True)
    ca = _finite(arterial_o2_ml_l, "arterial_o2_ml_l", positive=True)
    cv = _finite(venous_o2_ml_l, "venous_o2_ml_l", nonnegative=True)
    if cv > ca:
        raise ValueError("venous_o2_ml_l must be <= arterial_o2_ml_l")
    d_l = _finite(diffusing_capacity_ml_min_mmhg, "diffusing_capacity_ml_min_mmhg", nonnegative=True)
    beta_o2 = _finite(o2_solubility_ml_l_mmhg, "o2_solubility_ml_l_mmhg", positive=True)
    vo2 = q_co * (ca - cv)
    eq_frac = 1.0 - math.exp(-d_l / (q_co * beta_o2))
    return {
        "vo2_ml_min": vo2,
        "extraction_ratio": (ca - cv) / ca,
        "alveolar_equilibration_fraction": eq_frac,
    }


def hohmann_orbital_transfer(
    *,
    central_mass_kg: float = 5.9722e24,
    r1_m: float = 6.771e6,
    r2_m: float = 4.2164e7,
) -> dict[str, float]:
    """Two-impulse Hohmann orbital transfer delta-v budget and transfer time."""
    mass = _finite(central_mass_kg, "central_mass_kg", positive=True)
    r1 = _finite(r1_m, "r1_m", positive=True)
    r2 = _finite(r2_m, "r2_m", positive=True)
    if r1 == r2:
        raise ValueError("r1_m and r2_m must differ for orbital transfer")
    mu = G_GRAV * mass
    a_trans = 0.5 * (r1 + r2)
    v1 = math.sqrt(mu / r1)
    v2 = math.sqrt(mu / r2)
    v_trans_1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_trans))
    v_trans_2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_trans))
    dv1 = abs(v_trans_1 - v1)
    dv2 = abs(v2 - v_trans_2)
    t_trans = math.pi * math.sqrt((a_trans ** 3) / mu)
    return {
        "delta_v1_mps": dv1,
        "delta_v2_mps": dv2,
        "total_delta_v_mps": dv1 + dv2,
        "transfer_time_s": t_trans,
    }


def helmholtz_coil_field(
    *,
    coil_radius_m: float = 0.1,
    separation_m: float = 0.1,
    turns_n: int = 100,
    current_a: float = 2.0,
    axial_z_m: float = 0.0,
) -> dict[str, float]:
    """Axial magnetic flux density of a Helmholtz / coaxial coil pair."""
    r = _finite(coil_radius_m, "coil_radius_m", positive=True)
    d = _finite(separation_m, "separation_m", positive=True)
    n_turns = _positive_int(turns_n, "turns_n")
    i_cur = _finite(current_a, "current_a", nonnegative=True)
    z = _finite(axial_z_m, "axial_z_m")
    mu0 = 4.0e-7 * math.pi
    prefactor = 0.5 * mu0 * n_turns * i_cur * r * r

    def b_at(z_val: float) -> float:
        t1 = (r * r + (z_val - 0.5 * d) ** 2) ** -1.5
        t2 = (r * r + (z_val + 0.5 * d) ** 2) ** -1.5
        return prefactor * (t1 + t2)

    b_z = b_at(z)
    b_0 = b_at(0.0)
    return {
        "magnetic_field_t": b_z,
        "center_field_t": b_0,
        "relative_uniformity": b_z / b_0 if b_0 > 0.0 else 1.0,
    }


def foucault_coriolis_precession(
    *,
    latitude_deg: float = 35.6762,
    drop_height_m: float = 100.0,
    earth_omega_rad_s: float = 7.2921159e-5,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Foucault pendulum precession rate/period and Coriolis eastward deflection of a falling body."""
    lat = _finite(latitude_deg, "latitude_deg")
    if abs(lat) > 90.0:
        raise ValueError("latitude_deg must be in [-90, 90]")
    h = _finite(drop_height_m, "drop_height_m", nonnegative=True)
    omega = _finite(earth_omega_rad_s, "earth_omega_rad_s", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    lat_rad = math.radians(lat)
    omega_f = omega * math.sin(lat_rad)
    t_fall = math.sqrt((2.0 * h) / g)
    east_defl = (1.0 / 3.0) * omega * math.cos(lat_rad) * g * (t_fall ** 3)
    period_h = ((2.0 * math.pi) / abs(omega_f)) / 3600.0 if abs(omega_f) > 1e-15 else 0.0
    return {
        "foucault_omega_rad_s": omega_f,
        "foucault_period_h": period_h,
        "fall_time_s": t_fall,
        "east_deflection_m": east_defl,
    }


def autocatalytic_reaction_kinetics(
    time_s: float = 10.0,
    *,
    a0_m: float = 0.99,
    b0_m: float = 0.01,
    rate_const_per_m_s: float = 0.5,
) -> dict[str, float]:
    """Logistic autocatalytic reaction A + B -> 2B concentration and peak-rate time."""
    t = _finite(time_s, "time_s", nonnegative=True)
    a0 = _finite(a0_m, "a0_m", nonnegative=True)
    b0 = _finite(b0_m, "b0_m", positive=True)
    k = _finite(rate_const_per_m_s, "rate_const_per_m_s", positive=True)
    c_tot = a0 + b0
    b_t = c_tot / (1.0 + (a0 / b0) * math.exp(-k * c_tot * t))
    a_t = c_tot - b_t
    t_peak = math.log(a0 / b0) / (k * c_tot) if a0 > b0 else 0.0
    return {
        "conc_a_m": a_t,
        "conc_b_m": b_t,
        "peak_rate_time_s": t_peak,
        "max_rate_m_per_s": 0.25 * k * c_tot * c_tot,
    }


def luria_delbruck_poisson(
    *,
    n_final_cells: float = 1.0e8,
    n0_cells: float = 1.0e3,
    mutation_rate_per_div: float = 1.0e-8,
) -> dict[str, float]:
    """Luria-Delbruck fluctuation Poisson zero-mutant fraction and expected mutation events."""
    nf = _finite(n_final_cells, "n_final_cells", positive=True)
    n0 = _finite(n0_cells, "n0_cells", positive=True)
    if nf <= n0:
        raise ValueError("n_final_cells must be > n0_cells")
    mu = _finite(mutation_rate_per_div, "mutation_rate_per_div", positive=True)
    if mu >= 1.0:
        raise ValueError("mutation_rate_per_div must be < 1.0")
    m_events = mu * (nf - n0)
    p0 = math.exp(-m_events)
    return {
        "expected_mutation_events": m_events,
        "zero_mutant_fraction_p0": p0,
        "mutant_culture_fraction": 1.0 - p0,
        "generations": math.log2(nf / n0),
    }


def windkessel_arterial_pressure(
    time_s: float = 0.5,
    *,
    systolic_pressure_mmhg: float = 120.0,
    peripheral_resistance_mmhg_s_ml: float = 1.0,
    arterial_compliance_ml_mmhg: float = 1.5,
    mean_cardiac_output_ml_s: float = 85.0,
) -> dict[str, float]:
    """Two-element Windkessel diastolic arterial pressure decay and mean arterial pressure."""
    t = _finite(time_s, "time_s", nonnegative=True)
    p_sys = _finite(systolic_pressure_mmhg, "systolic_pressure_mmhg", positive=True)
    r_p = _finite(peripheral_resistance_mmhg_s_ml, "peripheral_resistance_mmhg_s_ml", positive=True)
    c_art = _finite(arterial_compliance_ml_mmhg, "arterial_compliance_ml_mmhg", positive=True)
    q_co = _finite(mean_cardiac_output_ml_s, "mean_cardiac_output_ml_s", nonnegative=True)
    tau = r_p * c_art
    return {
        "tau_s": tau,
        "diastolic_pressure_mmhg": p_sys * math.exp(-t / tau),
        "mean_arterial_pressure_mmhg": q_co * r_p,
    }


def water_wave_dispersion(
    *,
    wavelength_m: float = 1.0,
    depth_m: float = 10.0,
    surface_tension_n_m: float = 0.0728,
    density_kg_m3: float = 1000.0,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Gravity-capillary water wave dispersion, phase velocity, and group velocity."""
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    h = _finite(depth_m, "depth_m", positive=True)
    sigma = _finite(surface_tension_n_m, "surface_tension_n_m", nonnegative=True)
    rho = _finite(density_kg_m3, "density_kg_m3", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    k = (2.0 * math.pi) / lam
    kh = k * h
    tanh_kh = math.tanh(kh)
    sig_rho = sigma / rho
    omega2 = (g * k + sig_rho * (k ** 3)) * tanh_kh
    omega = math.sqrt(omega2)
    c_phase = omega / k
    sech2 = 1.0 - tanh_kh * tanh_kh
    domega2_dk = (g + 3.0 * sig_rho * k * k) * tanh_kh + (g * k + sig_rho * (k ** 3)) * h * sech2
    c_group = domega2_dk / (2.0 * omega)
    return {
        "angular_freq_rad_s": omega,
        "phase_velocity_mps": c_phase,
        "group_velocity_mps": c_group,
    }


def viscoelastic_maxwell_relaxation(
    time_s: float = 2.0,
    *,
    modulus_pa: float = 1.0e6,
    viscosity_pa_s: float = 2.0e6,
    initial_strain: float = 0.01,
) -> dict[str, float]:
    """Maxwell viscoelastic stress relaxation, elastic energy, and viscous dissipation."""
    t = _finite(time_s, "time_s", nonnegative=True)
    e_mod = _finite(modulus_pa, "modulus_pa", positive=True)
    eta = _finite(viscosity_pa_s, "viscosity_pa_s", positive=True)
    eps0 = _finite(initial_strain, "initial_strain", nonnegative=True)
    tau = eta / e_mod
    sigma0 = e_mod * eps0
    sigma_t = sigma0 * math.exp(-t / tau)
    u_total = 0.5 * e_mod * eps0 * eps0
    u_elastic = 0.5 * (sigma_t * sigma_t) / e_mod
    return {
        "relaxation_time_s": tau,
        "stress_pa": sigma_t,
        "elastic_energy_j_m3": u_elastic,
        "dissipated_energy_j_m3": u_total - u_elastic,
    }


def dielectric_capacitor_energy(
    *,
    plate_length_m: float = 0.1,
    plate_width_m: float = 0.1,
    plate_gap_m: float = 0.002,
    dielectric_kappa: float = 4.0,
    insertion_x_m: float = 0.05,
    voltage_v: float = 100.0,
) -> dict[str, float]:
    """Parallel-plate capacitor with partial dielectric insertion at constant voltage."""
    l_p = _finite(plate_length_m, "plate_length_m", positive=True)
    w_p = _finite(plate_width_m, "plate_width_m", positive=True)
    d_p = _finite(plate_gap_m, "plate_gap_m", positive=True)
    kappa = _finite(dielectric_kappa, "dielectric_kappa", positive=True)
    if kappa < 1.0:
        raise ValueError("dielectric_kappa must be >= 1.0")
    x = _finite(insertion_x_m, "insertion_x_m", nonnegative=True)
    if x > l_p:
        raise ValueError("insertion_x_m must be <= plate_length_m")
    v0 = _finite(voltage_v, "voltage_v", nonnegative=True)
    eps0 = 8.8541878128e-12
    c_x = ((eps0 * w_p) / d_p) * (l_p + (kappa - 1.0) * x)
    u_x = 0.5 * c_x * v0 * v0
    f_pull = 0.5 * ((eps0 * w_p) / d_p) * (kappa - 1.0) * v0 * v0
    return {
        "capacitance_f": c_x,
        "stored_energy_j": u_x,
        "pull_force_n": f_pull,
    }


def beer_lambert_photochemistry(
    *,
    molar_absorptivity_l_mol_cm: float = 1500.0,
    conc_mol_l: float = 0.001,
    path_length_cm: float = 1.0,
    incident_flux_w_m2: float = 100.0,
) -> dict[str, float]:
    """Beer-Lambert optical absorbance, transmittance, and absorbed irradiance."""
    eps = _finite(molar_absorptivity_l_mol_cm, "molar_absorptivity_l_mol_cm", nonnegative=True)
    conc = _finite(conc_mol_l, "conc_mol_l", nonnegative=True)
    path = _finite(path_length_cm, "path_length_cm", nonnegative=True)
    i0 = _finite(incident_flux_w_m2, "incident_flux_w_m2", nonnegative=True)
    absorbance = eps * conc * path
    transmittance = 10.0 ** (-absorbance)
    return {
        "absorbance": absorbance,
        "transmittance": transmittance,
        "absorbed_flux_w_m2": i0 * (1.0 - transmittance),
    }


def bergman_glucose_insulin(
    *,
    basal_glucose_mg_dl: float = 90.0,
    glucose_effectiveness_per_min: float = 0.02,
    p2_per_min: float = 0.025,
    p3_per_min2_mu_ml: float = 1.3e-5,
    insulin_excess_mu_ml: float = 30.0,
) -> dict[str, float]:
    """Bergman minimal model insulin sensitivity Si and steady-state plasma glucose."""
    g_b = _finite(basal_glucose_mg_dl, "basal_glucose_mg_dl", positive=True)
    s_g = _finite(glucose_effectiveness_per_min, "glucose_effectiveness_per_min", positive=True)
    p2 = _finite(p2_per_min, "p2_per_min", positive=True)
    p3 = _finite(p3_per_min2_mu_ml, "p3_per_min2_mu_ml", nonnegative=True)
    i_ex = _finite(insulin_excess_mu_ml, "insulin_excess_mu_ml", nonnegative=True)
    s_i = p3 / p2
    x_ss = s_i * i_ex
    g_ss = (s_g * g_b) / (s_g + x_ss)
    return {
        "insulin_sensitivity_si": s_i,
        "remote_insulin_action_per_min": x_ss,
        "steady_glucose_mg_dl": g_ss,
    }


def seir_epidemic_threshold(
    *,
    beta_per_day: float = 0.5,
    sigma_per_day: float = 0.2,
    gamma_per_day: float = 0.1,
) -> dict[str, float]:
    """SEIR epidemic basic reproduction number R0, herd immunity threshold, and initial growth rate."""
    beta = _finite(beta_per_day, "beta_per_day", nonnegative=True)
    sigma = _finite(sigma_per_day, "sigma_per_day", positive=True)
    gamma = _finite(gamma_per_day, "gamma_per_day", positive=True)
    r0 = beta / gamma
    herd = max(0.0, 1.0 - 1.0 / r0) if r0 > 0.0 else 0.0
    disc = (sigma - gamma) ** 2 + 4.0 * beta * sigma
    lambda_plus = 0.5 * (-(sigma + gamma) + math.sqrt(disc))
    return {
        "r0": r0,
        "herd_immunity_threshold": herd,
        "initial_growth_rate_per_day": lambda_plus,
    }


def eddington_luminosity_limit(
    *,
    stellar_mass_kg: float = 1.98847e30,
    luminosity_w: float = 3.828e26,
    opacity_m2_kg: float = 0.0398,
) -> dict[str, float]:
    """Eddington radiative luminosity limit and Eddington ratio for an accreting star."""
    mass = _finite(stellar_mass_kg, "stellar_mass_kg", positive=True)
    lum = _finite(luminosity_w, "luminosity_w", nonnegative=True)
    kappa = _finite(opacity_m2_kg, "opacity_m2_kg", positive=True)
    l_edd = (4.0 * math.pi * G_GRAV * mass * C_LIGHT) / kappa
    gamma_edd = lum / l_edd
    return {
        "eddington_luminosity_w": l_edd,
        "eddington_ratio": gamma_edd,
        "effective_gravity_factor": 1.0 - gamma_edd,
    }


def gauss_charged_sphere(
    *,
    total_charge_c: float = 1.0e-6,
    sphere_radius_m: float = 0.1,
    radial_r_m: float = 0.05,
    relative_permittivity: float = 1.0,
) -> dict[str, float]:
    """Gauss law radial electric field, potential, and electrostatic self-energy of a uniform sphere."""
    q = _finite(total_charge_c, "total_charge_c")
    r_sph = _finite(sphere_radius_m, "sphere_radius_m", positive=True)
    r = _finite(radial_r_m, "radial_r_m", nonnegative=True)
    eps_r = _finite(relative_permittivity, "relative_permittivity", positive=True)
    eps0 = 8.8541878128e-12
    k_coul = 1.0 / (4.0 * math.pi * eps0)
    if r <= r_sph:
        e_r = (k_coul / eps_r) * (q * r) / (r_sph ** 3)
        v_r = (k_coul * q / r_sph) * (1.0 + (1.0 / (2.0 * eps_r)) * (1.0 - (r / r_sph) ** 2))
    else:
        e_r = (k_coul * q) / (r * r)
        v_r = (k_coul * q) / r
    u_self = (3.0 * k_coul * q * q) / (5.0 * eps_r * r_sph)
    return {
        "electric_field_v_m": e_r,
        "potential_v": v_r,
        "self_energy_j": u_self,
    }


def coupled_pendulum_beats(
    *,
    mass_kg: float = 0.5,
    length_m: float = 1.0,
    coupling_k_n_per_m: float = 1.0,
    gravity_mps2: float = 9.80665,
) -> dict[str, float]:
    """Coupled identical pendulums normal-mode frequencies, beat frequency, and energy-transfer time."""
    m = _finite(mass_kg, "mass_kg", positive=True)
    l_m = _finite(length_m, "length_m", positive=True)
    k_c = _finite(coupling_k_n_per_m, "coupling_k_n_per_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    omega_in = math.sqrt(g / l_m)
    omega_anti = math.sqrt(g / l_m + (2.0 * k_c) / m)
    t_transfer = math.pi / (omega_anti - omega_in)
    return {
        "omega_in_phase_rad_s": omega_in,
        "omega_anti_phase_rad_s": omega_anti,
        "beat_freq_rad_s": 0.5 * (omega_anti - omega_in),
        "energy_transfer_time_s": t_transfer,
    }


def marcus_electron_transfer(
    *,
    reorganization_ev: float = 0.8,
    delta_g0_ev: float = -0.8,
    prefactor_per_s: float = 1.0e12,
    temperature_k: float = 298.15,
) -> dict[str, float]:
    """Marcus electron transfer activation barrier and rate constant including inverted region."""
    lam = _finite(reorganization_ev, "reorganization_ev", positive=True)
    dg0 = _finite(delta_g0_ev, "delta_g0_ev")
    k0 = _finite(prefactor_per_s, "prefactor_per_s", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    kb = 1.380649e-23
    dg_star = ((lam + dg0) ** 2) / (4.0 * lam)
    rate = k0 * math.exp(-(dg_star * E_CHARGE) / (kb * temp))
    return {
        "activation_energy_ev": dg_star,
        "rate_constant_per_s": rate,
        "is_inverted_region": 1.0 if (-dg0 > lam) else 0.0,
    }


def two_state_protein_folding(
    *,
    denaturant_m: float = 2.0,
    kf0_per_s: float = 100.0,
    ku0_per_s: float = 0.01,
    mf_per_m: float = 1.5,
    mu_per_m: float = 0.8,
) -> dict[str, float]:
    """Two-state protein folding/unfolding chevron kinetics and equilibrium folded fraction."""
    conc = _finite(denaturant_m, "denaturant_m", nonnegative=True)
    kf0 = _finite(kf0_per_s, "kf0_per_s", positive=True)
    ku0 = _finite(ku0_per_s, "ku0_per_s", positive=True)
    mf = _finite(mf_per_m, "mf_per_m", positive=True)
    mu = _finite(mu_per_m, "mu_per_m", positive=True)
    kf = kf0 * math.exp(-mf * conc)
    ku = ku0 * math.exp(mu * conc)
    k_obs = kf + ku
    return {
        "folding_rate_per_s": kf,
        "unfolding_rate_per_s": ku,
        "observed_rate_per_s": k_obs,
        "folded_fraction": kf / k_obs,
        "midpoint_denaturant_m": math.log(kf0 / ku0) / (mf + mu),
    }


def renal_clearance_gfr(
    *,
    plasma_conc_mg_ml: float = 0.1,
    urine_conc_mg_ml: float = 6.0,
    urine_flow_ml_min: float = 1.5,
    gfr_ml_min: float = 120.0,
) -> dict[str, float]:
    """Renal solute clearance, filtered load, net tubular secretion, and fractional excretion."""
    c_p = _finite(plasma_conc_mg_ml, "plasma_conc_mg_ml", positive=True)
    c_u = _finite(urine_conc_mg_ml, "urine_conc_mg_ml", nonnegative=True)
    v_u = _finite(urine_flow_ml_min, "urine_flow_ml_min", nonnegative=True)
    gfr = _finite(gfr_ml_min, "gfr_ml_min", positive=True)
    excretion = c_u * v_u
    clearance = excretion / c_p
    filtered = gfr * c_p
    return {
        "clearance_ml_min": clearance,
        "filtered_load_mg_min": filtered,
        "net_secretion_mg_min": excretion - filtered,
        "fractional_excretion": clearance / gfr,
    }


def mantle_rayleigh_convection(
    *,
    thermal_expansivity_per_k: float = 3.0e-5,
    gravity_mps2: float = 9.80665,
    delta_temp_k: float = 1500.0,
    layer_depth_m: float = 2.9e6,
    thermal_diffusivity_m2_s: float = 1.0e-6,
    kinematic_viscosity_m2_s: float = 1.0e17,
    critical_rayleigh: float = 657.5,
) -> dict[str, float]:
    """Thermal convection Rayleigh number and boundary-layer Nusselt heat-flux enhancement."""
    alpha = _finite(thermal_expansivity_per_k, "thermal_expansivity_per_k", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    dt = _finite(delta_temp_k, "delta_temp_k", nonnegative=True)
    depth = _finite(layer_depth_m, "layer_depth_m", positive=True)
    kappa = _finite(thermal_diffusivity_m2_s, "thermal_diffusivity_m2_s", positive=True)
    nu = _finite(kinematic_viscosity_m2_s, "kinematic_viscosity_m2_s", positive=True)
    ra_c = _finite(critical_rayleigh, "critical_rayleigh", positive=True)
    ra = (alpha * g * dt * (depth ** 3)) / (kappa * nu)
    nusselt = (ra / ra_c) ** (1.0 / 3.0) if ra > ra_c else 1.0
    return {
        "rayleigh_number": ra,
        "nusselt_number": nusselt,
        "is_convecting": 1.0 if ra > ra_c else 0.0,
    }


def crossed_eb_cycloid_drift(
    time_s: float = 1.0e-7,
    *,
    e_field_v_m: float = 1000.0,
    b_field_t: float = 0.01,
    charge_c: float = E_CHARGE,
    mass_kg: float = M_ELECTRON,
) -> dict[str, float]:
    """Charged particle cycloidal trajectory and E x B drift from rest in crossed fields."""
    t = _finite(time_s, "time_s", nonnegative=True)
    e_y = _finite(e_field_v_m, "e_field_v_m", nonnegative=True)
    b_z = _finite(b_field_t, "b_field_t", positive=True)
    q = _finite(charge_c, "charge_c", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    omega_c = (q * b_z) / m
    v_drift = e_y / b_z
    phase = omega_c * t
    x_t = v_drift * (t - math.sin(phase) / omega_c)
    y_t = (v_drift / omega_c) * (1.0 - math.cos(phase))
    return {
        "drift_speed_mps": v_drift,
        "cyclotron_omega_rad_s": omega_c,
        "x_m": x_t,
        "y_m": y_t,
        "kinetic_energy_j": q * e_y * y_t,
    }


def relativistic_doppler_optics(
    *,
    rest_freq_hz: float = 5.0e14,
    beta: float = 0.6,
    angle_deg: float = 0.0,
) -> dict[str, float]:
    """Special-relativistic longitudinal and transverse optical Doppler shift."""
    f0 = _finite(rest_freq_hz, "rest_freq_hz", positive=True)
    b = _finite(beta, "beta", nonnegative=True)
    if b >= 1.0:
        raise ValueError("beta must be < 1.0")
    ang = _finite(angle_deg, "angle_deg", nonnegative=True)
    if ang > 180.0:
        raise ValueError("angle_deg must be <= 180.0")
    gamma = 1.0 / math.sqrt(1.0 - b * b)
    f_obs = f0 / (gamma * (1.0 - b * math.cos(math.radians(ang))))
    return {
        "lorentz_gamma": gamma,
        "observed_freq_hz": f_obs,
        "redshift_z": (f0 / f_obs) - 1.0,
    }


def debye_huckel_activity(
    *,
    molality_mol_kg: float = 0.01,
    cation_charge: int = 1,
    anion_charge: int = 1,
    nu_cation: int = 1,
    nu_anion: int = 1,
    debye_a: float = 0.509,
) -> dict[str, float]:
    """Debye-Huckel limiting-law ionic strength and mean ionic activity coefficient."""
    m = _finite(molality_mol_kg, "molality_mol_kg", nonnegative=True)
    z_p = _positive_int(cation_charge, "cation_charge")
    z_m = _positive_int(anion_charge, "anion_charge")
    nu_p = _positive_int(nu_cation, "nu_cation")
    nu_m = _positive_int(nu_anion, "nu_anion")
    a_dh = _finite(debye_a, "debye_a", positive=True)
    ionic_strength = 0.5 * (nu_p * z_p * z_p + nu_m * z_m * z_m) * m
    log10_gamma = -a_dh * z_p * z_m * math.sqrt(ionic_strength)
    gamma_pm = 10.0 ** log10_gamma
    m_pm = m * ((nu_p ** nu_p) * (nu_m ** nu_m)) ** (1.0 / (nu_p + nu_m))
    return {
        "ionic_strength_mol_kg": ionic_strength,
        "mean_activity_coeff": gamma_pm,
        "mean_ionic_activity": m_pm * gamma_pm,
    }


def boltzmann_ion_channel(
    *,
    membrane_voltage_mv: float = -20.0,
    half_activation_mv: float = -30.0,
    slope_factor_mv: float = 8.0,
    max_conductance_ns: float = 20.0,
    reversal_potential_mv: float = 60.0,
) -> dict[str, float]:
    """Boltzmann voltage-gated ion channel open probability, conductance, and current."""
    v_m = _finite(membrane_voltage_mv, "membrane_voltage_mv")
    v_half = _finite(half_activation_mv, "half_activation_mv")
    k_slope = _finite(slope_factor_mv, "slope_factor_mv", positive=True)
    g_max = _finite(max_conductance_ns, "max_conductance_ns", nonnegative=True)
    e_rev = _finite(reversal_potential_mv, "reversal_potential_mv")
    p_open = 1.0 / (1.0 + math.exp(-(v_m - v_half) / k_slope))
    g_eff = g_max * p_open
    return {
        "open_probability": p_open,
        "conductance_ns": g_eff,
        "channel_current_pa": g_eff * (v_m - e_rev),
    }


def davenport_acid_base(
    *,
    pco2_mmhg: float = 40.0,
    hco3_meq_l: float = 24.0,
    co2_solubility_mm_mmhg: float = 0.0306,
    pka: float = 6.1,
) -> dict[str, float]:
    """Henderson-Hasselbalch plasma acid-base pH and dissolved CO2 for Davenport analysis."""
    pco2 = _finite(pco2_mmhg, "pco2_mmhg", positive=True)
    hco3 = _finite(hco3_meq_l, "hco3_meq_l", positive=True)
    alpha = _finite(co2_solubility_mm_mmhg, "co2_solubility_mm_mmhg", positive=True)
    pk_a = _finite(pka, "pka", positive=True)
    dissolved_co2 = alpha * pco2
    ph = pk_a + math.log10(hco3 / dissolved_co2)
    return {
        "ph": ph,
        "dissolved_co2_meq_l": dissolved_co2,
        "hco3_to_co2_ratio": hco3 / dissolved_co2,
    }


def oceanic_lithosphere_cooling(
    age_myr: float = 50.0,
    *,
    mantle_temp_k: float = 1600.0,
    surface_temp_k: float = 275.0,
    conductivity_w_m_k: float = 3.1,
    diffusivity_m2_s: float = 1.0e-6,
    thermal_expansivity_per_k: float = 3.0e-5,
    mantle_density_kg_m3: float = 3300.0,
    water_density_kg_m3: float = 1030.0,
    ridge_depth_m: float = 2500.0,
) -> dict[str, float]:
    """Half-space cooling model for oceanic lithosphere surface heat flow and seafloor depth."""
    age = _finite(age_myr, "age_myr", positive=True)
    t_m = _finite(mantle_temp_k, "mantle_temp_k", positive=True)
    t_0 = _finite(surface_temp_k, "surface_temp_k", positive=True)
    if t_m <= t_0:
        raise ValueError("mantle_temp_k must be > surface_temp_k")
    k_th = _finite(conductivity_w_m_k, "conductivity_w_m_k", positive=True)
    kappa = _finite(diffusivity_m2_s, "diffusivity_m2_s", positive=True)
    alpha = _finite(thermal_expansivity_per_k, "thermal_expansivity_per_k", positive=True)
    rho_m = _finite(mantle_density_kg_m3, "mantle_density_kg_m3", positive=True)
    rho_w = _finite(water_density_kg_m3, "water_density_kg_m3", nonnegative=True)
    if rho_m <= rho_w:
        raise ValueError("mantle_density_kg_m3 must be > water_density_kg_m3")
    d_ridge = _finite(ridge_depth_m, "ridge_depth_m", nonnegative=True)
    t_sec = age * 1.0e6 * 365.25 * 86400.0
    dt = t_m - t_0
    q_surf = (k_th * dt) / math.sqrt(math.pi * kappa * t_sec)
    subsidence = ((2.0 * rho_m * alpha * dt) / (rho_m - rho_w)) * math.sqrt((kappa * t_sec) / math.pi)
    return {
        "heat_flow_w_m2": q_surf,
        "subsidence_m": subsidence,
        "seafloor_depth_m": d_ridge + subsidence,
    }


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
    kb = 1.380649e-23
    gamma = 6.0 * math.pi * eta * r
    diff_coeff = (kb * temp) / gamma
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
    planet_mass_kg: float = 5.9722e24,
    planet_radius_m: float = 6.371e6,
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


EXAM_REFERENCE_CATALOG = {
    "atwood_machine": atwood_machine,
    "conical_pendulum": conical_pendulum,
    "banked_curve": banked_curve,
    "elastic_head_on_collision": elastic_head_on_collision,
    "planetary_escape_orbit": planetary_escape_orbit,
    "wheatstone_bridge_balance": wheatstone_bridge_balance,
    "lorentz_velocity_selector": lorentz_velocity_selector,
    "thin_lens_optics": thin_lens_optics,
    "compton_scattering": compton_scattering,
    "bohr_hydrogen_transition": bohr_hydrogen_transition,
    "arrhenius_kinetics": arrhenius_kinetics,
    "ideal_gas_cycle_efficiency": ideal_gas_cycle_efficiency,
    "hardy_weinberg_mutation_balance": hardy_weinberg_mutation_balance,
    "seismic_two_layer_refraction": seismic_two_layer_refraction,
    "helical_cyclotron_3d": helical_cyclotron_3d,
    "malus_polarizer_chain": malus_polarizer_chain,
    "faraday_electrolysis": faraday_electrolysis,
    "clausius_clapeyron_vapor": clausius_clapeyron_vapor,
    "dna_melting_curve": dna_melting_curve,
    "moist_adiabatic_foehn": moist_adiabatic_foehn,
    "ac_rlc_resonance": ac_rlc_resonance,
    "relativistic_constant_force": relativistic_constant_force,
    "ostwald_dilution_law": ostwald_dilution_law,
    "repressilator_oscillator": repressilator_oscillator,
    "goldman_hodgkin_katz_potential": goldman_hodgkin_katz_potential,
    "friedmann_flat_cosmos": friedmann_flat_cosmos,
    "rigid_body_rolling_energy": rigid_body_rolling_energy,
    "thin_film_interference": thin_film_interference,
    "solubility_product_common_ion": solubility_product_common_ion,
    "monod_wyman_changeux": monod_wyman_changeux,
    "ross_macdonald_vector": ross_macdonald_vector,
    "two_layer_greenhouse": two_layer_greenhouse,
    "infinite_well_quantum": infinite_well_quantum,
    "rc_filter_frequency_response": rc_filter_frequency_response,
    "buffer_capacity_henderson": buffer_capacity_henderson,
    "neural_cable_attenuation": neural_cable_attenuation,
    "saturable_pk_michaelis": saturable_pk_michaelis,
    "ekman_spiral_transport": ekman_spiral_transport,
    "planck_blackbody_radiation": planck_blackbody_radiation,
    "torricelli_tank_drain": torricelli_tank_drain,
    "gas_dissociation_kp": gas_dissociation_kp,
    "generalized_enzyme_inhibition": generalized_enzyme_inhibition,
    "morphogen_gradient_french_flag": morphogen_gradient_french_flag,
    "crustal_geotherm_radiogenic": crustal_geotherm_radiogenic,
    "couette_viscous_flow": couette_viscous_flow,
    "diffraction_grating_orders": diffraction_grating_orders,
    "diatomic_harmonic_vibrations": diatomic_harmonic_vibrations,
    "repeated_dosing_pk": repeated_dosing_pk,
    "wright_fisher_heterozygosity": wright_fisher_heterozygosity,
    "roche_limit_tidal": roche_limit_tidal,
    "radioactive_decay_chain": radioactive_decay_chain,
    "bragg_xray_diffraction": bragg_xray_diffraction,
    "donnan_membrane_equilibrium": donnan_membrane_equilibrium,
    "lotka_volterra_competition": lotka_volterra_competition,
    "jukes_cantor_evolution": jukes_cantor_evolution,
    "magnetic_rail_braking": magnetic_rail_braking,
    "damped_harmonic_oscillator": damped_harmonic_oscillator,
    "stefan_boltzmann_cooling": stefan_boltzmann_cooling,
    "doppler_acoustic_shift": doppler_acoustic_shift,
    "chemostat_monod_growth": chemostat_monod_growth,
    "pcr_amplification_kinetics": pcr_amplification_kinetics,
    "hydrostatic_barometric_atmosphere": hydrostatic_barometric_atmosphere,
    "brewster_fresnel_optics": brewster_fresnel_optics,
    "bernoulli_venturi_flow": bernoulli_venturi_flow,
    "relativistic_muon_decay": relativistic_muon_decay,
    "butler_volmer_kinetics": butler_volmer_kinetics,
    "central_dogma_expression": central_dogma_expression,
    "omori_seismic_epicenter": omori_seismic_epicenter,
    "acoustic_pipe_resonance": acoustic_pipe_resonance,
    "em_skin_depth": em_skin_depth,
    "quantum_barrier_tunneling": quantum_barrier_tunneling,
    "colligative_solution_properties": colligative_solution_properties,
    "cytokine_receptor_kinetics": cytokine_receptor_kinetics,
    "allee_population_threshold": allee_population_threshold,
    "dc_motor_back_emf": dc_motor_back_emf,
    "fabry_perot_etalon": fabry_perot_etalon,
    "vant_hoff_equilibrium": vant_hoff_equilibrium,
    "genetic_map_recombination": genetic_map_recombination,
    "fick_cardiac_oxygen_uptake": fick_cardiac_oxygen_uptake,
    "hohmann_orbital_transfer": hohmann_orbital_transfer,
    "helmholtz_coil_field": helmholtz_coil_field,
    "foucault_coriolis_precession": foucault_coriolis_precession,
    "autocatalytic_reaction_kinetics": autocatalytic_reaction_kinetics,
    "luria_delbruck_poisson": luria_delbruck_poisson,
    "windkessel_arterial_pressure": windkessel_arterial_pressure,
    "water_wave_dispersion": water_wave_dispersion,
    "viscoelastic_maxwell_relaxation": viscoelastic_maxwell_relaxation,
    "dielectric_capacitor_energy": dielectric_capacitor_energy,
    "beer_lambert_photochemistry": beer_lambert_photochemistry,
    "bergman_glucose_insulin": bergman_glucose_insulin,
    "seir_epidemic_threshold": seir_epidemic_threshold,
    "eddington_luminosity_limit": eddington_luminosity_limit,
    "gauss_charged_sphere": gauss_charged_sphere,
    "coupled_pendulum_beats": coupled_pendulum_beats,
    "marcus_electron_transfer": marcus_electron_transfer,
    "two_state_protein_folding": two_state_protein_folding,
    "renal_clearance_gfr": renal_clearance_gfr,
    "mantle_rayleigh_convection": mantle_rayleigh_convection,
    "crossed_eb_cycloid_drift": crossed_eb_cycloid_drift,
    "relativistic_doppler_optics": relativistic_doppler_optics,
    "debye_huckel_activity": debye_huckel_activity,
    "boltzmann_ion_channel": boltzmann_ion_channel,
    "davenport_acid_base": davenport_acid_base,
    "oceanic_lithosphere_cooling": oceanic_lithosphere_cooling,
    "induced_loop_entry": induced_loop_entry,
    "gaussian_wavepacket_spread": gaussian_wavepacket_spread,
    "einstein_smoluchowski_diffusion": einstein_smoluchowski_diffusion,
    "cheng_prusoff_ic50": cheng_prusoff_ic50,
    "guyton_cardiac_equilibrium": guyton_cardiac_equilibrium,
    "jeans_atmospheric_escape": jeans_atmospheric_escape,
}


def solve_exam_reference(system_id: str, **params: Any) -> dict[str, float]:
    """Dispatch a generalized exam-science reference model by system_id."""
    if system_id not in EXAM_REFERENCE_CATALOG:
        raise ValueError(f"unknown system_id: {system_id}")
    return EXAM_REFERENCE_CATALOG[system_id](**params)
