"""Closed-form steady-state reference for a plasma-hub multi-organ physiological network."""

from typing import Any

from ssislib.vacuum_validation import _finite


def default_organ_specs() -> dict[str, dict[str, float]]:
    """Return baseline plasma-hub organ parameters (plasma, kidney, liver, skin, lung)."""
    return {
        "kidney": {
            "production_rate": 0.0,
            "clearance_rate": 0.25,
            "from_plasma_rate": 0.4,
            "to_plasma_rate": 0.3,
        },
        "liver": {
            "production_rate": 0.3,
            "clearance_rate": 0.15,
            "from_plasma_rate": 0.35,
            "to_plasma_rate": 0.2,
        },
        "skin": {
            "production_rate": 0.1,
            "clearance_rate": 0.02,
            "from_plasma_rate": 0.15,
            "to_plasma_rate": 0.12,
        },
        "lung": {
            "production_rate": 0.0,
            "clearance_rate": 0.01,
            "from_plasma_rate": 0.5,
            "to_plasma_rate": 0.48,
        },
    }


def organ_network_steady_state(
    *,
    plasma_production_rate: float = 0.0,
    plasma_clearance_rate: float = 0.0,
    organs: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Return exact steady-state solute amounts across plasma and connected organs."""
    p_prod = _finite(plasma_production_rate, "plasma_production_rate", nonnegative=True)
    p_clear = _finite(plasma_clearance_rate, "plasma_clearance_rate", nonnegative=True)
    specs = organs if organs is not None else default_organ_specs()
    if not specs:
        raise ValueError("organs must not be empty")

    # For each organ i:
    # 0 = prod_i + k_pi * A_p - (k_ip + cl_i) * A_i  =>  A_i = (prod_i + k_pi * A_p) / denom_i
    # Substituting into plasma balance:
    # A_p * (p_clear + sum_i (k_pi * cl_i / denom_i)) = p_prod + sum_i (k_ip * prod_i / denom_i)
    eff_clear = p_clear
    eff_prod = p_prod
    parsed: dict[str, tuple[float, float, float, float]] = {}
    for name, cfg in specs.items():
        prod_i = _finite(cfg.get("production_rate", 0.0), f"{name}.production_rate", nonnegative=True)
        cl_i = _finite(cfg.get("clearance_rate", 0.0), f"{name}.clearance_rate", nonnegative=True)
        k_pi = _finite(cfg.get("from_plasma_rate", 0.0), f"{name}.from_plasma_rate", nonnegative=True)
        k_ip = _finite(cfg.get("to_plasma_rate", 0.0), f"{name}.to_plasma_rate", nonnegative=True)
        denom = k_ip + cl_i
        if denom <= 0.0:
            raise ValueError(f"{name} must have to_plasma_rate + clearance_rate > 0")
        parsed[name] = (prod_i, cl_i, k_pi, k_ip)
        eff_clear += (k_pi * cl_i) / denom
        eff_prod += (k_ip * prod_i) / denom

    if eff_clear <= 0.0:
        raise ValueError("network must have positive total clearance")

    a_plasma = eff_prod / eff_clear
    organ_amounts: dict[str, float] = {}
    total_prod = p_prod
    total_clear = p_clear * a_plasma
    for name, (prod_i, cl_i, k_pi, k_ip) in parsed.items():
        a_i = (prod_i + k_pi * a_plasma) / (k_ip + cl_i)
        organ_amounts[name] = a_i
        total_prod += prod_i
        total_clear += cl_i * a_i

    return {
        "plasma_amount": a_plasma,
        "organ_amounts": organ_amounts,
        "total_production_rate": total_prod,
        "total_clearance_rate": total_clear,
    }
