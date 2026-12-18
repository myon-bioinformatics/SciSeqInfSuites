"""Closed-form analytic reference for discrete Etch A Sketch aluminum-powder shake-erase decay."""

import math


def _validate_finite(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_unit_interval(name: str, value: float) -> float:
    val = _validate_finite(name, value)
    if val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return val


def etch_powder_decay_state(
    shake_steps: int,
    *,
    erase_fraction: float = 0.2,
    initial_visibility: float = 1.0,
    residual_floor: float = 0.0,
) -> dict[str, float]:
    """Return analytic trace visibility, powder coverage, and decay half-life after discrete shakes."""
    if isinstance(shake_steps, bool) or not isinstance(shake_steps, int) or shake_steps < 0:
        raise ValueError(f"shake_steps must be an int >= 0, got {shake_steps!r}")

    f = _validate_unit_interval("erase_fraction", erase_fraction)
    v0 = _validate_unit_interval("initial_visibility", initial_visibility)
    floor = _validate_unit_interval("residual_floor", residual_floor)
    if floor > v0:
        raise ValueError(f"residual_floor ({floor}) must be <= initial_visibility ({v0})")

    decay = (1.0 - f) ** shake_steps
    visibility = floor + (v0 - floor) * decay
    coverage = 1.0 - visibility

    if f == 0.0:
        half_life = math.inf
    elif f == 1.0:
        half_life = 0.0
    else:
        half_life = -math.log(2.0) / math.log(1.0 - f)

    return {
        "shake_steps": float(shake_steps),
        "erase_fraction": f,
        "trace_visibility": visibility,
        "powder_coverage": coverage,
        "conservation_sum": visibility + coverage,
        "half_life_steps": half_life,
    }
