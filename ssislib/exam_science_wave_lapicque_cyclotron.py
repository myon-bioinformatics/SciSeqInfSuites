"""Exam-science references from the Lapicque-excitation to cyclotron-radiation wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import C_LIGHT, EPSILON_0, E_CHARGE, H_PLANCK, M_ELECTRON, RYDBERG_EV, _positive_int
from ssislib.vacuum_validation import _finite


def lapicque_strength_duration(
    pulse_duration_s: float = 0.002,
    *,
    rheobase_current_a: float = 1.0e-9,
    membrane_tau_s: float = 0.005,
) -> dict[str, float]:
    """Lapicque excitable membrane strength-duration threshold current, charge, and chronaxie."""
    d = _finite(pulse_duration_s, "pulse_duration_s", positive=True)
    i_rh = _finite(rheobase_current_a, "rheobase_current_a", positive=True)
    tau = _finite(membrane_tau_s, "membrane_tau_s", positive=True)
    chronaxie = tau * math.log(2.0)
    factor = -math.expm1(-d / tau)
    if factor == 0.0:
        raise ValueError("pulse duration is too small relative to the membrane time constant")
    i_th = _finite(i_rh / factor, "threshold_current_a", positive=True)
    q_th = _finite(i_th * d, "threshold_charge_c", positive=True)
    ratio = _finite(1.0 / factor, "rheobase_ratio", positive=True)
    return {
        "chronaxie_s": chronaxie,
        "threshold_current_a": i_th,
        "threshold_charge_c": q_th,
        "rheobase_ratio": ratio,
    }


def moseley_xray_law(
    atomic_number: int = 29,
    *,
    screening_constant: float = 1.0,
    n_lower: int = 1,
    n_upper: int = 2,
) -> dict[str, float]:
    """Moseley characteristic X-ray photon energy, frequency, and wavelength."""
    z = _positive_int(atomic_number, "atomic_number")
    sigma = _finite(screening_constant, "screening_constant", nonnegative=True)
    n1 = _positive_int(n_lower, "n_lower")
    n2 = _positive_int(n_upper, "n_upper")
    if n2 <= n1:
        raise ValueError("n_upper must be > n_lower")
    z_eff = float(z) - sigma
    if z_eff <= 0.0:
        raise ValueError("atomic_number must exceed screening_constant")
    delta_inv_n2 = (1.0 / (n1 * n1)) - (1.0 / (n2 * n2))
    energy_ev = RYDBERG_EV * (z_eff * z_eff) * delta_inv_n2
    energy_j = energy_ev * E_CHARGE
    freq_hz = energy_j / H_PLANCK
    wavelength_m = (H_PLANCK * C_LIGHT) / energy_j
    return {
        "z_effective": z_eff,
        "photon_energy_ev": energy_ev,
        "frequency_hz": freq_hz,
        "wavelength_m": wavelength_m,
    }


def otto_cycle_thermodynamics(
    *,
    compression_ratio: float = 8.0,
    gamma: float = 1.4,
    t1_k: float = 300.0,
    t3_k: float = 1800.0,
    cv_j_mol_k: float = 20.786,
) -> dict[str, float]:
    """Ideal 4-stroke Otto cycle temperatures, heat transfer, net work, and thermal efficiency."""
    r = _finite(compression_ratio, "compression_ratio", positive=True)
    if r <= 1.0:
        raise ValueError("compression_ratio must be > 1")
    gam = _finite(gamma, "gamma", positive=True)
    if gam <= 1.0:
        raise ValueError("gamma must be > 1")
    t1 = _finite(t1_k, "t1_k", positive=True)
    t3 = _finite(t3_k, "t3_k", positive=True)
    cv = _finite(cv_j_mol_k, "cv_j_mol_k", positive=True)
    t2 = t1 * (r ** (gam - 1.0))
    if t3 <= t2:
        raise ValueError("t3_k must exceed post-compression temperature t2_k")
    t4 = t3 * (r ** (1.0 - gam))
    q_in = cv * (t3 - t2)
    q_out = cv * (t4 - t1)
    w_net = q_in - q_out
    eta = 1.0 - (r ** (1.0 - gam))
    return {
        "t2_k": t2,
        "t4_k": t4,
        "heat_in_j_mol": q_in,
        "heat_out_j_mol": q_out,
        "net_work_j_mol": w_net,
        "thermal_efficiency": eta,
    }


def mutation_selection_balance(
    *,
    mutation_rate: float = 1.0e-5,
    selection_coeff: float = 0.25,
    dominance_h: float = 0.0,
) -> dict[str, float]:
    """Haldane-Muller mutation-selection balance equilibrium allele frequency and genetic load."""
    mu = _finite(mutation_rate, "mutation_rate", positive=True)
    if mu >= 0.5:
        raise ValueError("mutation_rate must be < 0.5")
    s = _finite(selection_coeff, "selection_coeff", positive=True)
    if s > 1.0:
        raise ValueError("selection_coeff must be <= 1.0")
    h = _finite(dominance_h, "dominance_h", nonnegative=True)
    if h > 1.0:
        raise ValueError("dominance_h must be <= 1.0")
    if mu >= s:
        raise ValueError("mutation_rate must be < selection_coeff")
    if h == 0.0:
        q_eq = math.sqrt(mu / s)
        load = mu
    else:
        q_eq = min(1.0, mu / (h * s))
        load = 2.0 * h * s * q_eq * (1.0 - q_eq) + s * q_eq * q_eq
    return {
        "equilibrium_q": q_eq,
        "heterozygote_freq": 2.0 * q_eq * (1.0 - q_eq),
        "genetic_load": load,
    }


def thiem_aquifer_drawdown(
    radius_m: float = 50.0,
    *,
    pumping_rate_m3_s: float = 0.02,
    transmissivity_m2_s: float = 5.0e-3,
    well_radius_m: float = 0.2,
    well_head_m: float = 18.0,
    outer_radius_m: float = 500.0,
) -> dict[str, float]:
    """Steady-state radial confined-aquifer groundwater head and drawdown (Thiem equation)."""
    r = _finite(radius_m, "radius_m", positive=True)
    q = _finite(pumping_rate_m3_s, "pumping_rate_m3_s", positive=True)
    t_trans = _finite(transmissivity_m2_s, "transmissivity_m2_s", positive=True)
    rw = _finite(well_radius_m, "well_radius_m", positive=True)
    hw = _finite(well_head_m, "well_head_m", positive=True)
    r_out = _finite(outer_radius_m, "outer_radius_m", positive=True)
    if r < rw or r > r_out:
        raise ValueError("radius_m must lie within [well_radius_m, outer_radius_m]")
    if r_out <= rw:
        raise ValueError("outer_radius_m must be > well_radius_m")
    coeff = q / (2.0 * math.pi * t_trans)
    head_r = hw + coeff * math.log(r / rw)
    head_out = hw + coeff * math.log(r_out / rw)
    drawdown_r = head_out - head_r
    gradient = coeff / r
    return {
        "head_m": head_r,
        "outer_head_m": head_out,
        "drawdown_m": drawdown_r,
        "hydraulic_gradient": gradient,
    }


def cyclotron_larmor_radiation(
    *,
    b_field_t: float = 1.5,
    speed_mps: float = 1.0e7,
    charge_c: float = E_CHARGE,
    mass_kg: float = M_ELECTRON,
) -> dict[str, float]:
    """Non-relativistic cyclotron frequency, gyroradius, Larmor power, and damping timescale."""
    b = _finite(b_field_t, "b_field_t", positive=True)
    v = _finite(speed_mps, "speed_mps", positive=True)
    if v >= C_LIGHT:
        raise ValueError("speed_mps must be < speed of light")
    q = _finite(charge_c, "charge_c", positive=True)
    m = _finite(mass_kg, "mass_kg", positive=True)
    eps0 = EPSILON_0
    omega_c = (q * b) / m
    r_l = v / omega_c
    accel = omega_c * v
    power = (q * q * accel * accel) / (6.0 * math.pi * eps0 * (C_LIGHT ** 3))
    from ssislib.work_energy_reference import kinetic_energy

    ke = kinetic_energy(m, v)
    tau_rad = (3.0 * math.pi * eps0 * (m ** 3) * (C_LIGHT ** 3)) / ((q ** 4) * b * b)
    return {
        "cyclotron_omega_rad_s": omega_c,
        "gyroradius_m": r_l,
        "larmor_power_w": power,
        "kinetic_energy_j": ke,
        "radiative_damping_tau_s": tau_rad,
    }


MODELS = {
    "lapicque_strength_duration": lapicque_strength_duration,
    "moseley_xray_law": moseley_xray_law,
    "otto_cycle_thermodynamics": otto_cycle_thermodynamics,
    "mutation_selection_balance": mutation_selection_balance,
    "thiem_aquifer_drawdown": thiem_aquifer_drawdown,
    "cyclotron_larmor_radiation": cyclotron_larmor_radiation,
}
