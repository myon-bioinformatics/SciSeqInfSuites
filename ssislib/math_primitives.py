"""Numerically stable, domain-agnostic math primitives (stdlib only).

Replaces fragile ad-hoc formulas (catastrophic cancellation in 1 - cos(x),
quadratic formula b - sqrt(b^2 - 4c), and (exp(-r1*t) - exp(-r2*t)) / (r2 - r1)
near degenerate roots) with stable identities usable across physics, chemistry,
and pharmacokinetics modules.
"""

import math

from ssislib.vacuum_validation import _finite


def versine(theta: float) -> float:
    """Stable ``1 - cos(theta) = 2 * sin(theta / 2)^2`` without cancellation near 0."""
    theta = _finite(theta, "theta")
    s = math.sin(0.5 * theta)
    return 2.0 * s * s


def cos_diff(theta: float, theta0: float) -> float:
    """Stable ``cos(theta) - cos(theta0) = 2 * sin((theta0 + theta)/2) * sin((theta0 - theta)/2)``."""
    theta = _finite(theta, "theta")
    theta0 = _finite(theta0, "theta0")
    return 2.0 * math.sin(0.5 * (theta0 + theta)) * math.sin(0.5 * (theta0 - theta))


def complete_elliptic_k(k: float) -> float:
    """Complete elliptic integral of the first kind ``K(k)`` via arithmetic-geometric mean."""
    k = _finite(k, "k", nonnegative=True)
    if k >= 1.0:
        raise ValueError("k must be in [0, 1)")
    a = 1.0
    b = math.sqrt(1.0 - k * k)
    for _ in range(32):
        a_next = 0.5 * (a + b)
        b_next = math.sqrt(a * b)
        if abs(a_next - b_next) <= 1e-15 * a_next:
            a = a_next
            break
        a, b = a_next, b_next
    return math.pi / (2.0 * a)


def quadratic_positive_roots(b: float, c: float) -> tuple[float, float]:
    """Return ``(lambda_small, lambda_large)`` of ``lambda^2 - b*lambda + c = 0`` via Vieta's formula.

    Avoids catastrophic cancellation in ``0.5 * (b - sqrt(b^2 - 4c))`` when ``4c << b^2``.
    """
    b = _finite(b, "b", positive=True)
    c = _finite(c, "c", nonnegative=True)
    disc = math.sqrt(max(0.0, b * b - 4.0 * c))
    large = 0.5 * (b + disc)
    small = c / large if large > 0.0 else 0.0
    return small, large


def exp_diff_ratio(r1: float, r2: float, t: float) -> float:
    """Stable ``(exp(-r1*t) - exp(-r2*t)) / (r2 - r1)`` for ``t >= 0``, smooth at ``r1 == r2``."""
    r1 = _finite(r1, "r1")
    r2 = _finite(r2, "r2")
    t = _finite(t, "t", nonnegative=True)
    if t == 0.0:
        return 0.0
    r_min = min(r1, r2)
    u = abs(r2 - r1) * t
    if u < 1e-6:
        factor = 1.0 - 0.5 * u + (u * u) / 6.0 - (u * u * u) / 24.0
    else:
        factor = -math.expm1(-u) / u
    return t * math.exp(-r_min * t) * factor


def log_ratio_over_diff(r1: float, r2: float) -> float:
    """Stable ``ln(r1 / r2) / (r1 - r2)`` for positive ``r1, r2``, smooth at ``r1 == r2`` (``1 / r1``)."""
    r1 = _finite(r1, "r1", positive=True)
    r2 = _finite(r2, "r2", positive=True)
    rel = (r1 - r2) / r2
    if abs(rel) < 1e-6:
        # ln(1 + rel) / (r2 * rel) = (1 - rel/2 + rel^2/3 - rel^3/4) / r2
        return (1.0 - 0.5 * rel + (rel * rel) / 3.0 - (rel * rel * rel) / 4.0) / r2
    return math.log1p(rel) / (r1 - r2)
