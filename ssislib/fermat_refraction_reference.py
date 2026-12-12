"""Closed-form / exact Snell's law & Fermat optical-path reference."""

import math

from ssislib.vacuum_validation import _finite


def snell_refraction_point(
    *,
    n1: float = 1.0,
    n2: float = 1.5,
    y1_m: float = 1.0,
    y2_m: float = 1.0,
    dx_m: float = 1.5,
) -> dict[str, float]:
    """Solve Snell's law across a planar interface and return refraction point & optical path."""
    idx1 = _finite(n1, "n1", positive=True)
    idx2 = _finite(n2, "n2", positive=True)
    y1 = _finite(y1_m, "y1_m", positive=True)
    y2 = _finite(y2_m, "y2_m", positive=True)
    dx = _finite(dx_m, "dx_m", positive=True)

    def _d_opl(x: float) -> float:
        return idx1 * x / math.hypot(x, y1) - idx2 * (dx - x) / math.hypot(dx - x, y2)

    lo, hi = 0.0, dx
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _d_opl(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    x_opt = 0.5 * (lo + hi)
    l1 = math.hypot(x_opt, y1)
    l2 = math.hypot(dx - x_opt, y2)
    theta1 = math.atan2(x_opt, y1)
    theta2 = math.atan2(dx - x_opt, y2)

    return {
        "x_interface_m": x_opt,
        "theta1_rad": theta1,
        "theta2_rad": theta2,
        "optical_path_m": idx1 * l1 + idx2 * l2,
        "snell_residual": abs(idx1 * math.sin(theta1) - idx2 * math.sin(theta2)),
    }
