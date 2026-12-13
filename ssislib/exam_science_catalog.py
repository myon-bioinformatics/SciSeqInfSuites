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
}


def solve_exam_reference(system_id: str, **params: Any) -> dict[str, float]:
    """Dispatch a generalized exam-science reference model by system_id."""
    if system_id not in EXAM_REFERENCE_CATALOG:
        raise ValueError(f"unknown system_id: {system_id}")
    return EXAM_REFERENCE_CATALOG[system_id](**params)
