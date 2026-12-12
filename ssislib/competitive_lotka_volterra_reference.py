"""Closed-form two-species competitive Lotka-Volterra coexistence reference."""

from ssislib.vacuum_validation import _finite


def competitive_lv_coexistence(
    *,
    k1: float = 100.0,
    k2: float = 80.0,
    alpha12: float = 0.5,
    alpha21: float = 0.4,
) -> dict[str, float | bool]:
    """Return interior coexistence equilibrium (N1*, N2*) and mutual-invasion stability."""
    cap1 = _finite(k1, "k1", positive=True)
    cap2 = _finite(k2, "k2", positive=True)
    a12 = _finite(alpha12, "alpha12", nonnegative=True)
    a21 = _finite(alpha21, "alpha21", nonnegative=True)

    can_invade_1 = cap1 > a12 * cap2
    can_invade_2 = cap2 > a21 * cap1
    stable_coexistence = can_invade_1 and can_invade_2 and (a12 * a21 < 1.0)

    denom = 1.0 - a12 * a21
    if denom <= 0.0 or not (can_invade_1 and can_invade_2):
        n1_star = 0.0
        n2_star = 0.0
    else:
        n1_star = (cap1 - a12 * cap2) / denom
        n2_star = (cap2 - a21 * cap1) / denom

    return {
        "stable_coexistence": stable_coexistence,
        "n1_steady": n1_star,
        "n2_steady": n2_star,
    }
