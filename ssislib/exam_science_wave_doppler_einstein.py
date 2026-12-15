"""Exam-science references from the relativistic-Doppler to Einstein-solid wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import C_LIGHT, H_PLANCK, R_GAS
from ssislib.vacuum_validation import _finite


def relativistic_doppler_redshift(
    beta: float = 0.5,
    *,
    rest_wavelength_m: float = 5.0e-7,
) -> dict[str, float]:
    """Longitudinal relativistic Doppler factor, observed wavelength, redshift z, and energy ratio."""
    b = _finite(beta, "beta")
    if abs(b) >= 1.0:
        raise ValueError("beta must satisfy |beta| < 1")
    lam0 = _finite(rest_wavelength_m, "rest_wavelength_m", positive=True)
    # Positive beta = receding source -> longer wavelength (redshift)
    doppler_factor = math.sqrt((1.0 + b) / (1.0 - b))
    lam_obs = lam0 * doppler_factor
    freq0 = C_LIGHT / lam0
    freq_obs = freq0 / doppler_factor
    return {
        "doppler_factor": doppler_factor,
        "observed_wavelength_m": lam_obs,
        "observed_frequency_hz": freq_obs,
        "redshift_z": doppler_factor - 1.0,
        "energy_ratio": 1.0 / doppler_factor,
    }


def acid_base_titration_curve(
    base_volume_l: float = 0.0125,
    *,
    acid_conc_m: float = 0.1,
    acid_volume_l: float = 0.025,
    base_conc_m: float = 0.1,
    pka: float = 4.756,
    kw: float = 1.0e-14,
) -> dict[str, float]:
    """Exact charge-balance pH for monoprotic weak acid titrated with strong base."""
    vb = _finite(base_volume_l, "base_volume_l", nonnegative=True)
    ca = _finite(acid_conc_m, "acid_conc_m", positive=True)
    va = _finite(acid_volume_l, "acid_volume_l", positive=True)
    cb = _finite(base_conc_m, "base_conc_m", positive=True)
    pka_val = _finite(pka, "pka")
    kw_val = _finite(kw, "kw", positive=True)
    ka = 10.0 ** (-pka_val)
    v_tot = va + vb
    ca_eff = (ca * va) / v_tot
    cb_eff = (cb * vb) / v_tot

    def charge_residual(ph: float) -> float:
        h = 10.0 ** (-ph)
        oh = kw_val / h
        a_minus = ca_eff * (ka / (h + ka))
        return (h + cb_eff) - (oh + a_minus)

    lo, hi = 0.0, 14.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if charge_residual(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    ph_val = 0.5 * (lo + hi)
    v_eq = (ca * va) / cb
    return {
        "ph": ph_val,
        "equivalence_volume_l": v_eq,
        "titration_fraction": vb / v_eq,
        "h_plus_m": 10.0 ** (-ph_val),
    }


def luria_delbruck_fluctuation(
    *,
    mutation_rate: float = 2.0e-8,
    final_cells: float = 1.0e8,
    generations: float = 26.575424759,
) -> dict[str, float]:
    """Luria-Delbruck zero-mutant Poisson fraction, Lea-Coulson mean mutants, and Fano factor."""
    mu = _finite(mutation_rate, "mutation_rate", positive=True)
    if mu >= 1.0:
        raise ValueError("mutation_rate must be < 1")
    n_cells = _finite(final_cells, "final_cells", positive=True)
    gens = _finite(generations, "generations", positive=True)
    m_events = mu * n_cells
    p0 = math.exp(-m_events)
    mean_mutants = m_events * gens * math.log(2.0)
    fano_ratio = max(1.0, gens * math.log(2.0))
    return {
        "expected_mutation_events": m_events,
        "p0_zero_fraction": p0,
        "mean_mutants": mean_mutants,
        "fano_lower_bound": fano_ratio,
    }


def hill_muscle_contraction(
    load_force_n: float = 30.0,
    *,
    max_isometric_force_n: float = 100.0,
    hill_a_n: float = 25.0,
    hill_b_mps: float = 0.3,
) -> dict[str, float]:
    """Hill hyperbolic muscle force-velocity relation, mechanical power, and optimal load."""
    f = _finite(load_force_n, "load_force_n", nonnegative=True)
    f0 = _finite(max_isometric_force_n, "max_isometric_force_n", positive=True)
    if f > f0:
        raise ValueError("load_force_n must be <= max_isometric_force_n")
    a = _finite(hill_a_n, "hill_a_n", positive=True)
    b = _finite(hill_b_mps, "hill_b_mps", positive=True)
    v = (b * (f0 - f)) / (f + a)
    v_max = (b * f0) / a
    power = f * v
    f_opt = math.sqrt(a * (f0 + a)) - a
    v_opt = (b * (f0 - f_opt)) / (f_opt + a)
    return {
        "contraction_velocity_mps": v,
        "max_unloaded_velocity_mps": v_max,
        "mechanical_power_w": power,
        "optimal_force_n": f_opt,
        "max_power_w": f_opt * v_opt,
    }


def eyring_transition_state(
    temperature_k: float = 310.15,
    *,
    delta_h_j_mol: float = 55000.0,
    delta_s_j_mol_k: float = -40.0,
    transmission_kappa: float = 1.0,
) -> dict[str, float]:
    """Eyring transition-state rate constant, Gibbs activation barrier, and half-life."""
    temp = _finite(temperature_k, "temperature_k", positive=True)
    dh = _finite(delta_h_j_mol, "delta_h_j_mol")
    ds = _finite(delta_s_j_mol_k, "delta_s_j_mol_k")
    kappa = _finite(transmission_kappa, "transmission_kappa", positive=True)
    if kappa > 1.0:
        raise ValueError("transmission_kappa must be <= 1.0")
    kb = 1.380649e-23
    dg = dh - temp * ds
    prefactor = kappa * ((kb * temp) / H_PLANCK)
    rate_k = prefactor * math.exp(-dg / (R_GAS * temp))
    return {
        "delta_g_j_mol": dg,
        "eyring_prefactor_s": prefactor,
        "rate_constant_per_s": rate_k,
        "half_life_s": math.log(2.0) / rate_k if rate_k > 0.0 else float("inf"),
    }


def einstein_solid_heat_capacity(
    temperature_k: float = 300.0,
    *,
    einstein_temp_k: float = 240.0,
    moles: float = 1.0,
) -> dict[str, float]:
    """Einstein quantum crystal internal energy, heat capacity, and Dulong-Petit ratio."""
    temp = _finite(temperature_k, "temperature_k", positive=True)
    theta = _finite(einstein_temp_k, "einstein_temp_k", positive=True)
    n_mol = _finite(moles, "moles", positive=True)
    x = theta / temp
    if x > 500.0:
        cv = 0.0
        u_thermal = 0.0
    else:
        ex = math.exp(x)
        ex_m1 = math.expm1(x)
        cv = 3.0 * n_mol * R_GAS * (x * x) * (ex / (ex_m1 * ex_m1))
        u_thermal = (3.0 * n_mol * R_GAS * theta) / ex_m1
    u_zero = 1.5 * n_mol * R_GAS * theta
    dulong_petit = 3.0 * n_mol * R_GAS
    return {
        "heat_capacity_j_k": cv,
        "dulong_petit_limit_j_k": dulong_petit,
        "dulong_petit_fraction": cv / dulong_petit,
        "internal_energy_j": u_zero + u_thermal,
    }


MODELS = {
    "relativistic_doppler_redshift": relativistic_doppler_redshift,
    "acid_base_titration_curve": acid_base_titration_curve,
    "luria_delbruck_fluctuation": luria_delbruck_fluctuation,
    "hill_muscle_contraction": hill_muscle_contraction,
    "eyring_transition_state": eyring_transition_state,
    "einstein_solid_heat_capacity": einstein_solid_heat_capacity,
}
