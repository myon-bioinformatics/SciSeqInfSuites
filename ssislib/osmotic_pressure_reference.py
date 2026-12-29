"""Closed-form van 't Hoff osmotic pressure and hydrostatic equilibrium height reference."""

from ssislib.exam_science_common import R_GAS, STANDARD_GRAVITY_MPS2
from ssislib.vacuum_validation import _finite


def osmotic_equilibrium_height(
    *,
    molarity_mol_per_l: float = 0.1,
    vant_hoff_i: float = 2.0,
    temp_k: float = 298.15,
    density_kg_m3: float = 1000.0,
    g_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Return van 't Hoff osmotic pressure (Pa) and equilibrium column height (m)."""
    mol_l = _finite(molarity_mol_per_l, "molarity_mol_per_l", nonnegative=True)
    i_factor = _finite(vant_hoff_i, "vant_hoff_i", positive=True)
    temp = _finite(temp_k, "temp_k", positive=True)
    rho = _finite(density_kg_m3, "density_kg_m3", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)

    conc_mol_m3 = mol_l * 1000.0
    pi_pa = i_factor * conc_mol_m3 * R_GAS * temp
    height_m = pi_pa / (rho * g)

    return {
        "osmotic_pressure_pa": pi_pa,
        "equilibrium_height_m": height_m,
    }
