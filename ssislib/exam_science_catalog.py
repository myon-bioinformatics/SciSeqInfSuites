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
}


def solve_exam_reference(system_id: str, **params: Any) -> dict[str, float]:
    """Dispatch a generalized exam-science reference model by system_id."""
    if system_id not in EXAM_REFERENCE_CATALOG:
        raise ValueError(f"unknown system_id: {system_id}")
    return EXAM_REFERENCE_CATALOG[system_id](**params)
