"""Generalized exam-science reference wave: Helmholtz coils to oceanic lithosphere.

One file per wave: a new wave adds its own ``exam_science_wave_<slug>.py``
module (plus its own test file) and never appends to the catalog, to an
existing wave module, or to the shared catalog test. Parallel waves then
touch disjoint files and cannot conflict. ``MODELS`` is registered into
``EXAM_REFERENCE_CATALOG`` by automatic discovery in
``ssislib/exam_science_catalog.py``; duplicate system_ids are rejected there.
"""

import math

from ssislib.exam_science_common import (
    C_LIGHT,
    E_CHARGE,
    G_GRAV,
    M_ELECTRON,
    _positive_int,
)
from ssislib.vacuum_validation import _finite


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


MODELS = {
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
}
