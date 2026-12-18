"""Physics/chemistry conversion between molarity and molality via density.

Pure concentration-algebra definitions belong in Aoi. This module only
provides the SI density-mediated map used by physics consumers:
    m = c / (ρ - c M)
where c is amount concentration [mol/m³], ρ solution density [kg/m³],
M solute molar mass [kg/mol], and m is molality [mol/kg solvent].
A dilute solvent-density approximation m ≈ c / ρ_solvent is also exposed.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite


def molality_from_molarity(
    *,
    molarity_mol_per_m3: float = 100.0,
    solution_density_kg_m3: float = 1000.0,
    solute_molar_mass_kg_mol: float = 0.05844,
) -> dict[str, float]:
    """Return molality m = c / (ρ - c M) [mol/kg] from amount concentration."""
    c = _finite(molarity_mol_per_m3, "molarity_mol_per_m3", nonnegative=True)
    rho = _finite(solution_density_kg_m3, "solution_density_kg_m3", positive=True)
    molar_mass = _finite(solute_molar_mass_kg_mol, "solute_molar_mass_kg_mol", positive=True)
    solvent_mass_density = rho - c * molar_mass
    if solvent_mass_density <= 0.0:
        raise ValueError("solute mass fraction leaves non-positive solvent density")
    molality = c / solvent_mass_density
    return {
        "molality_mol_kg": molality,
        "solvent_mass_density_kg_m3": solvent_mass_density,
        "molarity_mol_per_m3": c,
    }


def molarity_from_molality(
    *,
    molality_mol_kg: float = 0.1,
    solution_density_kg_m3: float = 1000.0,
    solute_molar_mass_kg_mol: float = 0.05844,
) -> dict[str, float]:
    """Return amount concentration c = m ρ / (1 + m M) [mol/m³]."""
    molality = _finite(molality_mol_kg, "molality_mol_kg", nonnegative=True)
    rho = _finite(solution_density_kg_m3, "solution_density_kg_m3", positive=True)
    molar_mass = _finite(solute_molar_mass_kg_mol, "solute_molar_mass_kg_mol", positive=True)
    c = (molality * rho) / (1.0 + molality * molar_mass)
    return {
        "molarity_mol_per_m3": c,
        "molality_mol_kg": molality,
        "solution_density_kg_m3": rho,
    }


def dilute_molality_approx(
    *,
    molarity_mol_per_m3: float = 100.0,
    solvent_density_kg_m3: float = 997.0,
) -> dict[str, float]:
    """Return dilute approximation m ≈ c / ρ_solvent [mol/kg]."""
    c = _finite(molarity_mol_per_m3, "molarity_mol_per_m3", nonnegative=True)
    rho_s = _finite(solvent_density_kg_m3, "solvent_density_kg_m3", positive=True)
    return {
        "molality_mol_kg": c / rho_s,
        "molarity_mol_per_m3": c,
        "solvent_density_kg_m3": rho_s,
    }
