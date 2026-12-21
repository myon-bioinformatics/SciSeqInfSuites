"""Closed-form eigenvalue and time-constant reference for a two-stage RC ladder."""

import math

from ssislib.math_primitives import quadratic_positive_roots
from ssislib.parallel_plate_capacitor_reference import capacitor_energy_from_voltage
from ssislib.vacuum_validation import _finite


def two_stage_rc_poles(
    *,
    r1_ohm: float = 1000.0,
    c1_f: float = 1.0e-6,
    r2_ohm: float = 1000.0,
    c2_f: float = 1.0e-6,
    v_in: float = 5.0,
) -> dict[str, float]:
    """Return exact characteristic decay rates, time constants, and steady-state energy."""
    r1 = _finite(r1_ohm, "r1_ohm", positive=True)
    c1 = _finite(c1_f, "c1_f", positive=True)
    r2 = _finite(r2_ohm, "r2_ohm", positive=True)
    c2 = _finite(c2_f, "c2_f", positive=True)
    vin = _finite(v_in, "v_in")

    trace_neg = (1.0 / (r1 * c1)) + (1.0 / (r2 * c1)) + (1.0 / (r2 * c2))
    det = 1.0 / (r1 * r2 * c1 * c2)
    rate_slow, rate_fast = quadratic_positive_roots(trace_neg, det)

    return {
        "rate_fast_per_s": rate_fast,
        "rate_slow_per_s": rate_slow,
        "tau_fast_s": 1.0 / rate_fast,
        "tau_slow_s": 1.0 / rate_slow,
        "steady_energy_j": (
            capacitor_energy_from_voltage(c1, vin) + capacitor_energy_from_voltage(c2, vin)
        ),
    }
