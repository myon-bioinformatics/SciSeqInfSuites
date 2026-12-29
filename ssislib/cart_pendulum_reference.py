"""Closed-form small-oscillation reference for a pendulum on a movable cart."""

import math

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.math_primitives import hill_saturation
from ssislib.vacuum_validation import _finite


def cart_pendulum_small_oscillation(
    *,
    cart_mass_kg: float = 2.0,
    bob_mass_kg: float = 1.0,
    length_m: float = 0.8,
    g_mps2: float = STANDARD_GRAVITY_MPS2,
) -> dict[str, float]:
    """Return exact small-oscillation frequency and period for a cart-pendulum system."""
    m_cart = _finite(cart_mass_kg, "cart_mass_kg", positive=True)
    m_bob = _finite(bob_mass_kg, "bob_mass_kg", positive=True)
    length = _finite(length_m, "length_m", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)

    reduced_length = length * hill_saturation(m_cart, m_bob)
    omega = math.sqrt(g / reduced_length)
    period = (2.0 * math.pi) / omega
    return {
        "omega_rad_s": omega,
        "period_s": period,
        "effective_length_m": reduced_length,
    }
