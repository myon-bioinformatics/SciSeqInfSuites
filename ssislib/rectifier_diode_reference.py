"""Ideal diode and bridge-rectifier closed forms (no SPICE transient solver).

Assumptions:
- Ideal piecewise diode with fixed forward drop V_f (default 0 for textbook
  absolute-value idealization, or ~0.7 V for silicon).
- Half-wave: conducts only on positive excursions → V_out = max(V_in - V_f, 0).
- Full-wave bridge: two series drops when conducting →
  V_out = max(|V_in| - 2 V_f, 0). With V_f = 0 this is |V_in|.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite


def ideal_half_wave_rectifier(
    v_in_v: float,
    *,
    v_forward_v: float = 0.0,
) -> dict[str, float]:
    """Return half-wave output V_out = max(V_in - V_f, 0) [V]."""
    v_in = _finite(v_in_v, "v_in_v")
    v_f = _finite(v_forward_v, "v_forward_v", nonnegative=True)
    v_out = v_in - v_f
    if v_out < 0.0:
        v_out = 0.0
    return {
        "v_in_v": v_in,
        "v_forward_v": v_f,
        "v_out_v": v_out,
        "conducting": 1.0 if v_in > v_f else 0.0,
    }


def ideal_bridge_rectifier(
    v_in_v: float,
    *,
    v_forward_v: float = 0.0,
) -> dict[str, float]:
    """Return full-wave bridge output max(|V_in| - 2 V_f, 0) [V]."""
    v_in = _finite(v_in_v, "v_in_v")
    v_f = _finite(v_forward_v, "v_forward_v", nonnegative=True)
    magnitude = abs(v_in)
    drop = 2.0 * v_f
    v_out = magnitude - drop
    if v_out < 0.0:
        v_out = 0.0
    return {
        "v_in_v": v_in,
        "v_forward_v": v_f,
        "v_out_v": v_out,
        "conducting": 1.0 if magnitude > drop else 0.0,
    }
