"""Exam-science references from the Zeeman-splitting to Kleiber-scaling wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import C_LIGHT, E_CHARGE, H_PLANCK, M_ELECTRON, STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def zeeman_spectral_splitting(
    b_field_t: float = 2.0,
    *,
    wavelength_m: float = 5.0e-7,
    magnetic_quantum_ml: int = 1,
) -> dict[str, float]:
    """Normal Zeeman energy, frequency, and wavelength splitting in a magnetic field."""
    b = _finite(b_field_t, "b_field_t", nonnegative=True)
    lam0 = _finite(wavelength_m, "wavelength_m", positive=True)
    if isinstance(magnetic_quantum_ml, bool) or not isinstance(magnetic_quantum_ml, int):
        raise ValueError("magnetic_quantum_ml must be an integer")
    hbar = H_PLANCK / (2.0 * math.pi)
    mu_b = (E_CHARGE * hbar) / (2.0 * M_ELECTRON)
    delta_e_j = magnetic_quantum_ml * mu_b * b
    delta_freq_hz = delta_e_j / H_PLANCK
    delta_lam_m = -((lam0 * lam0) / C_LIGHT) * delta_freq_hz
    return {
        "bohr_magneton_j_t": mu_b,
        "delta_energy_j": delta_e_j,
        "delta_energy_ev": delta_e_j / E_CHARGE,
        "delta_frequency_hz": delta_freq_hz,
        "delta_wavelength_m": delta_lam_m,
    }


def quadratic_drag_fall(
    time_s: float = 2.0,
    *,
    mass_kg: float = 1.0,
    drag_coeff_kg_m: float = 0.25,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Vertical free fall with quadratic air drag: speed, distance, and terminal speed."""
    t = _finite(time_s, "time_s", nonnegative=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    c2 = _finite(drag_coeff_kg_m, "drag_coeff_kg_m", positive=True)
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    v_term = math.sqrt((m * g) / c2)
    arg = (g * t) / v_term
    speed = v_term * math.tanh(arg)
    if arg > 20.0:
        ln_cosh = arg - math.log(2.0)
    else:
        ln_cosh = math.log(math.cosh(arg))
    dist = ((v_term * v_term) / g) * ln_cosh
    return {
        "terminal_speed_mps": v_term,
        "speed_mps": speed,
        "distance_m": dist,
    }


def goldbeter_koshland_switch(
    *,
    v1_rate: float = 1.2,
    v2_rate: float = 1.0,
    k1_norm: float = 0.05,
    k2_norm: float = 0.05,
) -> dict[str, float]:
    """Goldbeter-Koshland zero-order ultrasensitive covalent modification steady state."""
    v1 = _finite(v1_rate, "v1_rate", nonnegative=True)
    v2 = _finite(v2_rate, "v2_rate", positive=True)
    k1 = _finite(k1_norm, "k1_norm", positive=True)
    k2 = _finite(k2_norm, "k2_norm", positive=True)
    ratio = v1 / v2
    if v1 == 0.0:
        w_star = 0.0
    elif abs(ratio - 1.0) < 1.0e-12:
        w_star = k2 / (k1 + k2)
    else:
        b = (ratio - 1.0) - k2 * ratio - k1
        disc = b * b + 4.0 * (ratio - 1.0) * k2 * ratio
        w_star = (b + math.sqrt(max(0.0, disc))) / (2.0 * (ratio - 1.0))
        w_star = max(0.0, min(1.0, w_star))
    return {
        "rate_ratio": ratio,
        "steady_state_w": w_star,
        "unmodified_fraction": 1.0 - w_star,
    }


def alveolar_ventilation_equation(
    *,
    alveolar_ventilation_l_min: float = 4.2,
    co2_production_l_min: float = 0.2,
    inspired_o2_fraction: float = 0.21,
    barometric_pressure_mmhg: float = 760.0,
    water_vapor_mmhg: float = 47.0,
    respiratory_quotient: float = 0.8,
) -> dict[str, float]:
    """Pulmonary alveolar CO2 and O2 partial pressures from ventilation and metabolic RQ."""
    va = _finite(alveolar_ventilation_l_min, "alveolar_ventilation_l_min", positive=True)
    vco2 = _finite(co2_production_l_min, "co2_production_l_min", nonnegative=True)
    fio2 = _finite(inspired_o2_fraction, "inspired_o2_fraction", nonnegative=True)
    if fio2 > 1.0:
        raise ValueError("inspired_o2_fraction must be <= 1.0")
    pb = _finite(barometric_pressure_mmhg, "barometric_pressure_mmhg", positive=True)
    ph2o = _finite(water_vapor_mmhg, "water_vapor_mmhg", nonnegative=True)
    if ph2o >= pb:
        raise ValueError("water_vapor_mmhg must be < barometric_pressure_mmhg")
    rq = _finite(respiratory_quotient, "respiratory_quotient", positive=True)
    paco2 = (863.0 * vco2) / va
    pio2 = fio2 * (pb - ph2o)
    pao2 = pio2 - (paco2 / rq)
    return {
        "inspired_po2_mmhg": pio2,
        "alveolar_pco2_mmhg": paco2,
        "alveolar_po2_mmhg": pao2,
    }


def rb_sr_isochron_dating(
    *,
    rb87_sr86_ratio: float = 2.0,
    initial_sr87_sr86: float = 0.704,
    age_years: float = 1.0e9,
    decay_constant_per_yr: float = 1.397e-11,
) -> dict[str, float]:
    """Rubidium-strontium geochronology isochron slope and daughter isotope ratio."""
    rb_sr = _finite(rb87_sr86_ratio, "rb87_sr86_ratio", nonnegative=True)
    sr0 = _finite(initial_sr87_sr86, "initial_sr87_sr86", positive=True)
    age = _finite(age_years, "age_years", nonnegative=True)
    lam = _finite(decay_constant_per_yr, "decay_constant_per_yr", positive=True)
    slope = math.expm1(lam * age)
    sr_ratio = sr0 + rb_sr * slope
    return {
        "isochron_slope": slope,
        "sr87_sr86_ratio": sr_ratio,
        "recovered_age_years": math.log1p(slope) / lam,
    }


def kleiber_metabolic_scaling(
    body_mass_kg: float = 70.0,
    *,
    bmr_coeff_w_kg34: float = 3.4,
    heart_rate_coeff_hz_kg14: float = 3.6,
    lifespan_coeff_s_kg14: float = 8.0e8,
) -> dict[str, float]:
    """Kleiber 3/4-power basal metabolic scaling and lifetime heartbeat invariance."""
    mass = _finite(body_mass_kg, "body_mass_kg", positive=True)
    b0 = _finite(bmr_coeff_w_kg34, "bmr_coeff_w_kg34", positive=True)
    f0 = _finite(heart_rate_coeff_hz_kg14, "heart_rate_coeff_hz_kg14", positive=True)
    t0 = _finite(lifespan_coeff_s_kg14, "lifespan_coeff_s_kg14", positive=True)
    bmr = b0 * (mass ** 0.75)
    mass_specific = bmr / mass
    heart_rate = f0 * (mass ** -0.25)
    lifespan = t0 * (mass ** 0.25)
    return {
        "basal_metabolic_rate_w": bmr,
        "mass_specific_rate_w_kg": mass_specific,
        "heart_rate_hz": heart_rate,
        "lifespan_s": lifespan,
        "lifetime_heartbeats": heart_rate * lifespan,
    }


MODELS = {
    "zeeman_spectral_splitting": zeeman_spectral_splitting,
    "quadratic_drag_fall": quadratic_drag_fall,
    "goldbeter_koshland_switch": goldbeter_koshland_switch,
    "alveolar_ventilation_equation": alveolar_ventilation_equation,
    "rb_sr_isochron_dating": rb_sr_isochron_dating,
    "kleiber_metabolic_scaling": kleiber_metabolic_scaling,
}
