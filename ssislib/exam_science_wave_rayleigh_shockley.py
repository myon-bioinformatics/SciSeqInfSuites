"""Exam-science references from the Rayleigh-scattering to Shockley-diode wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import E_CHARGE, K_BOLTZMANN, STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def rayleigh_scattering_extinction(
    wavelength_m: float = 4.5e-7,
    *,
    ref_wavelength_m: float = 5.5e-7,
    ref_optical_depth: float = 0.1,
) -> dict[str, float]:
    """Rayleigh atmospheric scattering optical depth (lambda^-4) and transmittance."""
    lam = _finite(wavelength_m, "wavelength_m", positive=True)
    lam0 = _finite(ref_wavelength_m, "ref_wavelength_m", positive=True)
    tau0 = _finite(ref_optical_depth, "ref_optical_depth", nonnegative=True)
    tau = tau0 * ((lam0 / lam) ** 4)
    trans = math.exp(-tau)
    return {
        "optical_depth": tau,
        "transmittance": trans,
        "scattered_fraction": 1.0 - trans,
    }


def physical_pendulum_steiner(
    pivot_distance_m: float = 0.25,
    *,
    mass_kg: float = 2.0,
    i_cm_kg_m2: float = 0.125,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Rigid-body physical pendulum period via Steiner parallel-axis theorem."""
    d = _finite(pivot_distance_m, "pivot_distance_m", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    i_cm = _finite(i_cm_kg_m2, "i_cm_kg_m2", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    i_total = i_cm + m * d * d
    omega = math.sqrt((m * g * d) / i_total)
    period = (2.0 * math.pi) / omega
    d_opt = math.sqrt(i_cm / m)
    period_min = 2.0 * math.pi * math.sqrt((2.0 * d_opt) / g)
    return {
        "moment_of_inertia_kg_m2": i_total,
        "angular_frequency_rad_s": omega,
        "period_s": period,
        "optimal_pivot_m": d_opt,
        "min_period_s": period_min,
    }


def langmuir_hinshelwood_catalysis(
    pressure_a_pa: float = 2.0,
    *,
    pressure_b_pa: float = 1.0,
    k_ads_a_per_pa: float = 0.5,
    k_ads_b_per_pa: float = 1.0,
    rate_const: float = 10.0,
) -> dict[str, float]:
    """Langmuir-Hinshelwood bimolecular surface catalysis rate and optimal reactant pressure."""
    pa = _finite(pressure_a_pa, "pressure_a_pa", nonnegative=True)
    pb = _finite(pressure_b_pa, "pressure_b_pa", nonnegative=True)
    ka = _finite(k_ads_a_per_pa, "k_ads_a_per_pa", positive=True)
    kb = _finite(k_ads_b_per_pa, "k_ads_b_per_pa", positive=True)
    k_cat = _finite(rate_const, "rate_const", positive=True)
    denom = 1.0 + ka * pa + kb * pb
    theta_a = (ka * pa) / denom
    theta_b = (kb * pb) / denom
    theta_vac = 1.0 / denom
    rate = k_cat * theta_a * theta_b
    pa_opt = (1.0 + kb * pb) / ka
    return {
        "coverage_a": theta_a,
        "coverage_b": theta_b,
        "vacant_fraction": theta_vac,
        "reaction_rate": rate,
        "optimal_pressure_a_pa": pa_opt,
    }


def starling_capillary_filtration(
    axial_fraction: float = 0.5,
    *,
    pc_arteriolar_mmhg: float = 35.0,
    pc_venular_mmhg: float = 15.0,
    pi_capillary_mmhg: float = 25.0,
    p_interstitial_mmhg: float = 0.0,
    pi_interstitial_mmhg: float = 3.0,
    reflection_sigma: float = 0.9,
    filtration_kf: float = 0.1,
) -> dict[str, float]:
    """Starling capillary net filtration pressure and equilibrium transition position."""
    frac = _finite(axial_fraction, "axial_fraction", nonnegative=True)
    if frac > 1.0:
        raise ValueError("axial_fraction must be <= 1.0")
    pc_a = _finite(pc_arteriolar_mmhg, "pc_arteriolar_mmhg", nonnegative=True)
    pc_v = _finite(pc_venular_mmhg, "pc_venular_mmhg", nonnegative=True)
    if pc_v > pc_a:
        raise ValueError("pc_venular_mmhg must be <= pc_arteriolar_mmhg")
    pi_c = _finite(pi_capillary_mmhg, "pi_capillary_mmhg", nonnegative=True)
    p_i = _finite(p_interstitial_mmhg, "p_interstitial_mmhg")
    pi_i = _finite(pi_interstitial_mmhg, "pi_interstitial_mmhg", nonnegative=True)
    sigma = _finite(reflection_sigma, "reflection_sigma", nonnegative=True)
    if sigma > 1.0:
        raise ValueError("reflection_sigma must be <= 1.0")
    kf = _finite(filtration_kf, "filtration_kf", positive=True)

    pc_x = pc_a - (pc_a - pc_v) * frac
    oncotic_pull = sigma * (pi_c - pi_i)
    nfp = (pc_x - p_i) - oncotic_pull
    flux = kf * nfp
    # A point is defined only for a unique root in the observed interval.
    # Preserve the catalog's finite numeric output contract (no NaN/None).
    offset = (pc_a - p_i) - oncotic_pull
    drop = pc_a - pc_v
    result = {
        "capillary_pressure_mmhg": pc_x,
        "net_filtration_pressure_mmhg": nfp,
        "filtration_flux": flux,
        "zero_filtration_fraction_defined": float(drop > 0.0 and 0.0 <= offset <= drop),
        "zero_filtration_everywhere": float(drop == 0.0 and offset == 0.0),
        "zero_filtration_root_outside_domain": float(drop > 0.0 and not 0.0 <= offset <= drop),
    }
    if not all(math.isfinite(value) for value in (offset, *result.values())):
        raise ValueError("filtration outputs are outside representable range")
    if result["zero_filtration_fraction_defined"]:
        result["zero_filtration_fraction"] = offset / drop
    return result


def dupuit_unconfined_aquifer(
    x_m: float = 50.0,
    *,
    length_m: float = 100.0,
    head_left_m: float = 10.0,
    head_right_m: float = 4.0,
    hydraulic_k_mps: float = 1.0e-4,
) -> dict[str, float]:
    """Dupuit-Forchheimer unconfined aquifer parabolic water table and unit-width discharge."""
    x = _finite(x_m, "x_m", nonnegative=True)
    length = _finite(length_m, "length_m", positive=True)
    if x > length:
        raise ValueError("x_m must be <= length_m")
    h1 = _finite(head_left_m, "head_left_m", positive=True)
    h2 = _finite(head_right_m, "head_right_m", positive=True)
    k_hyd = _finite(hydraulic_k_mps, "hydraulic_k_mps", positive=True)
    h_sq = h1 * h1 - (h1 * h1 - h2 * h2) * (x / length)
    h_x = math.sqrt(h_sq)
    discharge_q = (k_hyd * (h1 * h1 - h2 * h2)) / (2.0 * length)
    dh_dx = -(h1 * h1 - h2 * h2) / (2.0 * length * h_x)
    return {
        "water_table_head_m": h_x,
        "unit_discharge_m2_s": discharge_q,
        "hydraulic_slope": dh_dx,
    }


def shockley_diode_iv(
    bias_voltage_v: float = 0.65,
    *,
    saturation_current_a: float = 1.0e-12,
    ideality_n: float = 1.0,
    temperature_k: float = 300.0,
) -> dict[str, float]:
    """Shockley ideal diode current, dynamic resistance, and power dissipation."""
    v = _finite(bias_voltage_v, "bias_voltage_v")
    i_s = _finite(saturation_current_a, "saturation_current_a", positive=True)
    n_id = _finite(ideality_n, "ideality_n", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    v_t = (n_id * K_BOLTZMANN * temp) / E_CHARGE
    if not math.isfinite(v_t) or v_t <= 0.0:
        raise ValueError("thermal voltage is outside representable range")
    arg = v / v_t
    if not math.isfinite(arg) or arg > 100.0:
        raise ValueError("bias_voltage_v exceeds safe exponential range")
    current = i_s * math.expm1(arg)
    # Recover the derivative directly instead of adding two nearly equal
    # opposite currents (expm1 can already have rounded to -1).
    conductance = (i_s / v_t) * math.exp(arg)
    if not math.isfinite(conductance) or conductance <= 0.0:
        raise ValueError("dynamic conductance is outside representable range")
    dyn_res = 1.0 / conductance
    power = current * v
    if not all(math.isfinite(value) for value in (current, dyn_res, power)):
        raise ValueError("diode outputs are outside representable range")
    return {
        "thermal_voltage_v": v_t,
        "diode_current_a": current,
        "dynamic_resistance_ohm": dyn_res,
        "power_dissipation_w": power,
    }


MODELS = {
    "rayleigh_scattering_extinction": rayleigh_scattering_extinction,
    "physical_pendulum_steiner": physical_pendulum_steiner,
    "langmuir_hinshelwood_catalysis": langmuir_hinshelwood_catalysis,
    "starling_capillary_filtration": starling_capillary_filtration,
    "dupuit_unconfined_aquifer": dupuit_unconfined_aquifer,
    "shockley_diode_iv": shockley_diode_iv,
}
