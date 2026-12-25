"""Closed-form Semenov thermal explosion criticality reference."""

from ssislib.exam_science_common import R_GAS
from ssislib.vacuum_validation import _finite


def semenov_critical_ambient(
    *,
    activation_energy_j_per_mol: float = 80000.0,
    t_ambient_k: float = 350.0,
) -> dict[str, float]:
    """Return Frank-Kamenetskii / Semenov critical temperature rise DeltaT_crit = R*Ta^2/Ea."""
    ea = _finite(activation_energy_j_per_mol, "activation_energy_j_per_mol", positive=True)
    ta = _finite(t_ambient_k, "t_ambient_k", positive=True)

    delta_t_crit = (R_GAS * ta * ta) / ea
    return {
        "delta_t_crit_k": delta_t_crit,
        "critical_temp_k": ta + delta_t_crit,
    }
