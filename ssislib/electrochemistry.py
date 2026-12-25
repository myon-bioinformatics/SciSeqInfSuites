"""Closed-form electrochemistry for declared reactions; no transport or kinetics.

Amounts are mol, charge is C, temperature is K, potential is V. Faraday
transfer functions use nonnegative charge magnitude; ionic charge and
reaction Gibbs energy are signed. Stoichiometric coefficients are integers.
Activities are dimensionless, including explicit unit activity for pure phases.
"""
import math

from ssislib.exam_science_common import FARADAY_C_PER_MOL, R_GAS as GAS_CONSTANT_J_PER_MOL_K
from ssislib.vacuum_validation import _finite


def _integer(value, name, *, positive=False, nonzero=False):
    if type(value) is not int or (positive and value <= 0) or (nonzero and value == 0):
        raise ValueError(f"{name} must be an integer in range")
    return value


def _names(mapping):
    if not isinstance(mapping, dict) or not mapping or any(
            type(name) is not str or not name.strip() for name in mapping):
        raise ValueError("expected a nonempty named mapping")
    return set(mapping)


def _same_species(first, second):
    if _names(first) != _names(second):
        raise ValueError("species keys must match exactly")


def faraday_from_charge(charge_c, electrons_per_reaction):
    """Return electron amount and reaction extent from transferred charge magnitude."""
    charge = _finite(charge_c, "charge_c", nonnegative=True)
    n = _integer(electrons_per_reaction, "electrons_per_reaction", positive=True)
    electrons = charge / FARADAY_C_PER_MOL
    return {"charge_c": charge, "electrons_mol": electrons, "reaction_mol": electrons / n}


def faraday_stoichiometry(current_a, duration_s, electrons_per_reaction):
    """Constant current magnitude times duration, with the same Faraday conversion."""
    current = _finite(current_a, "current_a", nonnegative=True)
    duration = _finite(duration_s, "duration_s", nonnegative=True)
    return faraday_from_charge(current * duration, electrons_per_reaction)


def charge_from_extent(reaction_mol, electrons_per_reaction):
    """Return transferred electron amount and charge magnitude for a known extent."""
    extent = _finite(reaction_mol, "reaction_mol", nonnegative=True)
    n = _integer(electrons_per_reaction, "electrons_per_reaction", positive=True)
    electrons = _finite(extent * n, "electrons_mol")
    return {"reaction_mol": extent, "electrons_mol": electrons,
            "charge_c": _finite(electrons * FARADAY_C_PER_MOL, "charge_c")}


def reaction_capacity(reactant_moles, reactant_coefficients, electrons_per_reaction):
    """Theoretical stoichiometric capacity for a declared forward reaction.

    All consumed species and their positive coefficient magnitudes are
    required. This upper bound excludes kinetics, losses and voltage cutoffs.
    """
    _same_species(reactant_moles, reactant_coefficients)
    extent = min(_finite(amount, name, nonnegative=True) /
                 _integer(reactant_coefficients[name], name, positive=True)
                 for name, amount in reactant_moles.items())
    return charge_from_extent(extent, electrons_per_reaction)


def log_reaction_quotient(activities, stoichiometry):
    """Return ln(Q) without multiplying activity powers; products positive."""
    _same_species(activities, stoichiometry)
    return _finite(math.fsum(_integer(stoichiometry[name], name, nonzero=True) *
                             math.log(_finite(activity, name, positive=True))
                             for name, activity in activities.items()), "log_reaction_quotient")


def nernst_emf(standard_emf_v, electrons_per_reaction, log_q, *, temperature_k=298.15):
    """Reversible potential of the stated reaction, not loaded terminal voltage.

    The caller supplies E° at the applicable temperature and ln(Q) with the
    same reaction orientation and electron stoichiometry.
    """
    standard = _finite(standard_emf_v, "standard_emf_v")
    n = _integer(electrons_per_reaction, "electrons_per_reaction", positive=True)
    temp = _finite(temperature_k, "temperature_k", positive=True)
    log_q = _finite(log_q, "log_q")
    return _finite(standard - (GAS_CONSTANT_J_PER_MOL_K / FARADAY_C_PER_MOL / n) *
                   temp * log_q, "emf_v")


def gibbs_energy_j_per_mol(emf_v, electrons_per_reaction):
    """Signed reaction Gibbs energy per mole of reaction: -n F E."""
    n = _integer(electrons_per_reaction, "electrons_per_reaction", positive=True)
    return _finite(-_finite(emf_v, "emf_v") * FARADAY_C_PER_MOL * n, "gibbs_energy_j_per_mol")


def ionic_charge_c(amount_mol, charge_number):
    """Signed electric charge of a specified amount of species with integer z."""
    amount = _finite(amount_mol, "amount_mol", nonnegative=True)
    z = _integer(charge_number, "charge_number")
    return _finite(amount * z * FARADAY_C_PER_MOL, "ionic_charge_c")


def ionic_strength_molar(concentrations, charge_numbers):
    """Ionic strength in mol/L, using declared concentrations and integer z."""
    _same_species(concentrations, charge_numbers)
    return _finite(math.fsum(0.5 * _finite(c, name, nonnegative=True) *
                             _integer(charge_numbers[name], name) ** 2
                             for name, c in concentrations.items()), "ionic_strength_molar")


def reaction_balance(stoichiometry, species):
    """Audit exact element and charge balance, not infer/balance a reaction.

    Signed integer coefficients: reactants negative, products positive.
    Each species explicitly declares elements and integer charge_number.
    The empty element mapping denotes an electron only (charge -1).
    Electrons belong in half reactions, not a net cell reaction.
    """
    _same_species(stoichiometry, species)
    coefficients = {name: _integer(value, name, nonzero=True)
                    for name, value in stoichiometry.items()}
    if not min(coefficients.values()) < 0 < max(coefficients.values()):
        raise ValueError("reaction requires reactants and products")
    residuals = {}
    charge = 0
    for name, coefficient in coefficients.items():
        record = species[name]
        if not isinstance(record, dict) or set(record) != {"elements", "charge_number"}:
            raise ValueError(f"invalid composition: {name}")
        elements = record["elements"]
        z = _integer(record["charge_number"], name)
        if not isinstance(elements, dict) or (not elements and z != -1):
            raise ValueError(f"invalid element mapping: {name}")
        if elements:
            _names(elements)
        for element, count in elements.items():
            residuals[element] = residuals.get(element, 0) + coefficient * _integer(count, element, positive=True)
        charge += coefficient * z
    return {"element_residuals": dict(sorted(residuals.items())), "charge_residual": charge,
            "balanced": charge == 0 and all(value == 0 for value in residuals.values())}
