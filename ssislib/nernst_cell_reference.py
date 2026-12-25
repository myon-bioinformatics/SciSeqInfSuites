"""Closed-form Nernst concentration cell electrochemistry reference."""

import math

from ssislib.exam_science_common import FARADAY_C_PER_MOL as FARADAY, R_GAS
from ssislib.simulation_inputs import validate_positive_int
from ssislib.vacuum_validation import _finite


def electrochemical_gibbs_energy(valence_z: int, cell_potential_v: float) -> float:
    """Return cell Gibbs energy ``ΔG = −z F E`` [J/mol]."""
    valence_z = validate_positive_int(valence_z, "valence_z")
    potential = _finite(cell_potential_v, "cell_potential_v")
    energy = -valence_z * FARADAY * potential
    if not math.isfinite(energy):
        raise ValueError("electrochemical_gibbs_energy must be a finite number")
    return float(energy)


def nernst_concentration_cell(
    *,
    c_anode_m: float = 0.01,
    c_cathode_m: float = 1.0,
    valence_z: int = 2,
    temp_k: float = 298.15,
) -> dict[str, float]:
    """Return Nernst open-circuit cell potential, equilibrium concentration, and Gibbs drop."""
    ca = _finite(c_anode_m, "c_anode_m", positive=True)
    cc = _finite(c_cathode_m, "c_cathode_m", positive=True)
    valence_z = validate_positive_int(valence_z, "valence_z")
    temp = _finite(temp_k, "temp_k", positive=True)

    e_cell = ((R_GAS * temp) / (valence_z * FARADAY)) * math.log(cc / ca)
    delta_g = electrochemical_gibbs_energy(valence_z, e_cell)
    c_eq = 0.5 * (ca + cc)

    return {
        "e_cell_v": e_cell,
        "delta_g_j_per_mol": delta_g,
        "c_equilibrium_m": c_eq,
    }
