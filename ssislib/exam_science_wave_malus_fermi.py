"""Exam-science references from the Malus-polarizer to Fermi-Dirac wave.

Registered automatically by exam_science_catalog; do not append to its
frozen base.
"""
import math
from ssislib.exam_science_common import EARTH_OMEGA_RAD_S, E_CHARGE, STANDARD_GRAVITY_MPS2, _positive_int
from ssislib.vacuum_validation import _finite


def malus_polarizer_stack(
    *,
    total_angle_deg: float = 90.0,
    num_polarizers: int = 3,
    incident_intensity: float = 1.0,
) -> dict[str, float]:
    """Transmitted intensity through an N-plate evenly stepped polarizer cascade."""
    theta_deg = _finite(total_angle_deg, "total_angle_deg", nonnegative=True)
    n_plates = _positive_int(num_polarizers, "num_polarizers")
    i0 = _finite(incident_intensity, "incident_intensity", positive=True)
    step_rad = math.radians(theta_deg) / n_plates
    transmittance = (math.cos(step_rad) ** 2) ** n_plates
    return {
        "step_angle_deg": theta_deg / n_plates,
        "transmittance": transmittance,
        "transmitted_intensity": i0 * transmittance,
    }


def dielectric_capacitor_insertion(
    insertion_depth_m: float = 0.05,
    *,
    plate_length_m: float = 0.1,
    empty_capacitance_f: float = 1.0e-10,
    dielectric_kappa: float = 4.0,
    voltage_v: float = 100.0,
) -> dict[str, float]:
    """Partially inserted dielectric slab capacitance, stored energy, and constant-V pulling force."""
    x = _finite(insertion_depth_m, "insertion_depth_m", nonnegative=True)
    length = _finite(plate_length_m, "plate_length_m", positive=True)
    if x > length:
        raise ValueError("insertion_depth_m must be <= plate_length_m")
    c0 = _finite(empty_capacitance_f, "empty_capacitance_f", positive=True)
    kappa = _finite(dielectric_kappa, "dielectric_kappa", positive=True)
    if kappa < 1.0:
        raise ValueError("dielectric_kappa must be >= 1.0")
    v = _finite(voltage_v, "voltage_v", nonnegative=True)
    cap_x = c0 * (1.0 + (kappa - 1.0) * (x / length))
    from ssislib.parallel_plate_capacitor_reference import capacitor_energy_from_voltage

    energy_v = capacitor_energy_from_voltage(cap_x, v)
    force_const_v = 0.5 * c0 * ((kappa - 1.0) / length) * v * v
    return {
        "capacitance_f": cap_x,
        "stored_energy_j": energy_v,
        "pulling_force_n": force_const_v,
        "charge_c": cap_x * v,
    }


def scatchard_bivalent_binding(
    free_ligand_nm: float = 15.0,
    *,
    receptor_nm: float = 10.0,
    sites_n: int = 2,
    kd_nm: float = 10.0,
) -> dict[str, float]:
    """Scatchard receptor-ligand binding saturation and bound-over-free ratio."""
    lig = _finite(free_ligand_nm, "free_ligand_nm", nonnegative=True)
    r_tot = _finite(receptor_nm, "receptor_nm", positive=True)
    n_sites = _positive_int(sites_n, "sites_n")
    kd = _finite(kd_nm, "kd_nm", positive=True)
    b_max = n_sites * r_tot
    sat = lig / (kd + lig)
    bound = b_max * sat
    scatchard_ratio = (b_max - bound) / kd
    return {
        "max_binding_nm": b_max,
        "bound_ligand_nm": bound,
        "fractional_saturation": sat,
        "scatchard_ratio": scatchard_ratio,
    }


def henderson_bicarbonate_buffer(
    *,
    bicarbonate_mm: float = 24.0,
    pco2_mmhg: float = 40.0,
    solubility_mm_mmhg: float = 0.03,
    pka: float = 6.1,
) -> dict[str, float]:
    """Physiological arterial blood Henderson-Hasselbalch bicarbonate buffer pH and H+ concentration."""
    hco3 = _finite(bicarbonate_mm, "bicarbonate_mm", positive=True)
    pco2 = _finite(pco2_mmhg, "pco2_mmhg", positive=True)
    alpha = _finite(solubility_mm_mmhg, "solubility_mm_mmhg", positive=True)
    pka_val = _finite(pka, "pka")
    dissolved_co2 = alpha * pco2
    ph_val = pka_val + math.log10(hco3 / dissolved_co2)
    h_plus_m = 10.0 ** (-ph_val)
    return {
        "dissolved_co2_mm": dissolved_co2,
        "ph": ph_val,
        "h_plus_nm": h_plus_m * 1.0e9,
        "hco3_co2_ratio": hco3 / dissolved_co2,
    }


def thermal_wind_shear(
    altitude_m: float = 5000.0,
    *,
    latitude_deg: float = 45.0,
    meridional_temp_grad_k_m: float = -8.0e-6,
    ref_temp_k: float = 270.0,
    surface_u_mps: float = 5.0,
    gravity_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Atmospheric thermal wind vertical shear and zonal geostrophic wind speed."""
    z = _finite(altitude_m, "altitude_m", nonnegative=True)
    lat = _finite(latitude_deg, "latitude_deg")
    if lat == 0.0 or abs(lat) > 90.0:
        raise ValueError("latitude_deg must be non-zero in [-90, 90]")
    dt_dy = _finite(meridional_temp_grad_k_m, "meridional_temp_grad_k_m")
    t0 = _finite(ref_temp_k, "ref_temp_k", positive=True)
    u0 = _finite(surface_u_mps, "surface_u_mps")
    g = _finite(gravity_mps2, "gravity_mps2", positive=True)
    omega_earth = EARTH_OMEGA_RAD_S
    f_cor = 2.0 * omega_earth * math.sin(math.radians(lat))
    du_dz = -(g / (f_cor * t0)) * dt_dy
    return {
        "coriolis_f_per_s": f_cor,
        "thermal_wind_shear_per_s": du_dz,
        "zonal_wind_mps": u0 + du_dz * z,
    }


def fermi_dirac_occupation(
    energy_ev: float = 0.05,
    *,
    fermi_ev: float = 0.0,
    temperature_k: float = 300.0,
) -> dict[str, float]:
    """Fermi-Dirac occupation probability and particle-hole complement."""
    e_val = _finite(energy_ev, "energy_ev")
    mu = _finite(fermi_ev, "fermi_ev")
    temp = _finite(temperature_k, "temperature_k", positive=True)
    from ssislib.kinetic_theory_reference import K_BOLTZMANN
    from ssislib.quantum_occupation_reference import fermi_dirac_occupation_probability

    occ = fermi_dirac_occupation_probability(e_val * E_CHARGE, mu * E_CHARGE, temp)
    return {
        "occupation_probability": occ,
        "hole_probability": 1.0 - occ,
        "thermal_energy_ev": (K_BOLTZMANN / E_CHARGE) * temp,
    }


MODELS = {
    "malus_polarizer_stack": malus_polarizer_stack,
    "dielectric_capacitor_insertion": dielectric_capacitor_insertion,
    "scatchard_bivalent_binding": scatchard_bivalent_binding,
    "henderson_bicarbonate_buffer": henderson_bicarbonate_buffer,
    "thermal_wind_shear": thermal_wind_shear,
    "fermi_dirac_occupation": fermi_dirac_occupation,
}
