"""Exam-science references from the Wien-bridge to cantilever-beam wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import E_CHARGE, FARADAY_C_PER_MOL, H_PLANCK, M_ELECTRON, R_GAS, _positive_int
from ssislib.vacuum_validation import _finite


def wien_bridge_oscillator(
    omega_rad_s: float = 1000.0,
    *,
    resistance_ohm: float = 1000.0,
    capacitance_f: float = 1.0e-6,
) -> dict[str, float]:
    """Wien bridge RC bandpass resonance frequency, transfer gain, and phase."""
    omega = _finite(omega_rad_s, "omega_rad_s", positive=True)
    r = _finite(resistance_ohm, "resistance_ohm", positive=True)
    c = _finite(capacitance_f, "capacitance_f", positive=True)
    omega0 = 1.0 / (r * c)
    x = omega * r * c
    imag_term = x - (1.0 / x)
    gain = 1.0 / math.sqrt(9.0 + imag_term * imag_term)
    phase_rad = -math.atan2(imag_term, 3.0)
    return {
        "resonance_omega_rad_s": omega0,
        "resonance_freq_hz": omega0 / (2.0 * math.pi),
        "transfer_gain": gain,
        "phase_rad": phase_rad,
        "required_loop_gain": 3.0,
    }


def davisson_germer_diffraction(
    accelerating_voltage_v: float = 54.0,
    *,
    lattice_spacing_m: float = 2.15e-10,
    order_n: int = 1,
) -> dict[str, float]:
    """Davisson-Germer electron de Broglie wavelength and surface-grating diffraction angle."""
    v = _finite(accelerating_voltage_v, "accelerating_voltage_v", positive=True)
    d = _finite(lattice_spacing_m, "lattice_spacing_m", positive=True)
    n = _positive_int(order_n, "order_n")
    lam = H_PLANCK / math.sqrt(2.0 * M_ELECTRON * E_CHARGE * v)
    sin_theta = (n * lam) / d
    if sin_theta > 1.0:
        raise ValueError("diffraction condition exceeds sin(theta) <= 1")
    theta_rad = math.asin(sin_theta)
    return {
        "de_broglie_wavelength_m": lam,
        "diffraction_angle_rad": theta_rad,
        "diffraction_angle_deg": math.degrees(theta_rad),
    }


def fitzhugh_nagumo_excitability(
    *,
    v_state: float = 0.0,
    w_state: float = 0.0,
    ext_current: float = 0.5,
    a_param: float = 0.7,
    b_param: float = 0.8,
    epsilon: float = 0.08,
) -> dict[str, float]:
    """FitzHugh-Nagumo excitable membrane nullclines, vector field, and local Jacobian."""
    v = _finite(v_state, "v_state")
    w = _finite(w_state, "w_state")
    i_ext = _finite(ext_current, "ext_current")
    a = _finite(a_param, "a_param")
    b = _finite(b_param, "b_param", positive=True)
    eps = _finite(epsilon, "epsilon", positive=True)
    dv_dt = v - (v ** 3) / 3.0 - w + i_ext
    dw_dt = eps * (v + a - b * w)
    v_nullcline = v - (v ** 3) / 3.0 + i_ext
    w_nullcline = (v + a) / b
    trace_j = (1.0 - v * v) - eps * b
    det_j = eps * (1.0 - b * (1.0 - v * v))
    return {
        "dv_dt": dv_dt,
        "dw_dt": dw_dt,
        "v_nullcline_w": v_nullcline,
        "w_nullcline_w": w_nullcline,
        "jacobian_trace": trace_j,
        "jacobian_det": det_j,
    }


def chemiosmotic_proton_motive(
    *,
    membrane_potential_mv: float = 150.0,
    delta_ph: float = 1.0,
    temperature_k: float = 310.15,
    h_per_atp: float = 4.0,
) -> dict[str, float]:
    """Mitchell chemiosmotic proton-motive force and Gibbs free energy per mole of H+."""
    dpsi_mv = _finite(membrane_potential_mv, "membrane_potential_mv")
    dph = _finite(delta_ph, "delta_ph")
    temp = _finite(temperature_k, "temperature_k", positive=True)
    n_h = _finite(h_per_atp, "h_per_atp", positive=True)
    nernst_mv = (1000.0 * math.log(10.0) * R_GAS * temp) / FARADAY_C_PER_MOL
    pmf_mv = dpsi_mv + nernst_mv * dph
    dg_h_kj_mol = -(FARADAY_C_PER_MOL * (pmf_mv * 1.0e-3)) / 1000.0
    return {
        "nernst_slope_mv": nernst_mv,
        "proton_motive_force_mv": pmf_mv,
        "delta_g_h_kj_mol": dg_h_kj_mol,
        "max_atp_energy_kj_mol": -n_h * dg_h_kj_mol,
    }


def gutenberg_richter_seismicity(
    magnitude_m: float = 6.0,
    *,
    a_value: float = 5.0,
    b_value: float = 1.0,
) -> dict[str, float]:
    """Gutenberg-Richter cumulative earthquake count and seismic radiated energy."""
    mag = _finite(magnitude_m, "magnitude_m")
    a = _finite(a_value, "a_value")
    b = _finite(b_value, "b_value", positive=True)
    log10_n = a - b * mag
    count_n = 10.0 ** log10_n
    log10_energy_j = 4.8 + 1.5 * mag
    energy_j = 10.0 ** log10_energy_j
    return {
        "log10_cumulative_count": log10_n,
        "cumulative_count": count_n,
        "log10_radiated_energy_j": log10_energy_j,
        "radiated_energy_j": energy_j,
    }


def cantilever_beam_bending(
    x_m: float = 1.0,
    *,
    length_m: float = 2.0,
    end_load_n: float = 100.0,
    flexural_rigidity_nm2: float = 2000.0,
) -> dict[str, float]:
    """Euler-Bernoulli cantilever beam deflection, slope, bending moment, and strain energy."""
    x = _finite(x_m, "x_m", nonnegative=True)
    length = _finite(length_m, "length_m", positive=True)
    if x > length:
        raise ValueError("x_m must be <= length_m")
    p = _finite(end_load_n, "end_load_n", nonnegative=True)
    ei = _finite(flexural_rigidity_nm2, "flexural_rigidity_nm2", positive=True)
    deflection = (p * x * x * (3.0 * length - x)) / (6.0 * ei)
    slope = (p * x * (2.0 * length - x)) / (2.0 * ei)
    moment = p * (length - x)
    tip_deflection = (p * (length ** 3)) / (3.0 * ei)
    from ssislib.young_modulus_reference import axial_strain_energy

    strain_energy = axial_strain_energy(p, tip_deflection)
    return {
        "deflection_m": deflection,
        "slope_rad": slope,
        "bending_moment_nm": moment,
        "tip_deflection_m": tip_deflection,
        "strain_energy_j": strain_energy,
    }


MODELS = {
    "wien_bridge_oscillator": wien_bridge_oscillator,
    "davisson_germer_diffraction": davisson_germer_diffraction,
    "fitzhugh_nagumo_excitability": fitzhugh_nagumo_excitability,
    "chemiosmotic_proton_motive": chemiosmotic_proton_motive,
    "gutenberg_richter_seismicity": gutenberg_richter_seismicity,
    "cantilever_beam_bending": cantilever_beam_bending,
}
