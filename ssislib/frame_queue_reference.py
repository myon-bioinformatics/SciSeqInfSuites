"""Closed-form frame arithmetic, queue-overflow and bound-sandwich checks.

SSIS layer for github.io #1119 (a discrete-state speedrun result found with
AI assistance: an achieved input sequence of 3,416 frames, a proved lower
bound no input sequence can beat, and a screen-update queue whose overflow
corrupts neighbouring memory into arbitrary code execution).  This module
holds only the general criteria -- no game ROM, assets or site-specific
constants are baked in; frame counts and capacities are caller inputs:

- frame <-> second conversion and the gap to a reference run, in frames
  and seconds, under an explicit frame-rate definition;
- the queue-overflow criterion: queued bytes ``>`` capacity, the overflow
  size, and which queued item first crosses the capacity boundary;
- the bound sandwich: an achieved value (upper bound) against a proved
  lower bound, the remaining gap, and whether optimality is proved
  (gap == 0).

The discrete toy simulation of overflow -> corruption -> input-as-code
belongs to FluidFullSpeedSimulation; state-space search / abstraction
mathematics belongs to Aoi.
"""

from collections.abc import Sequence

from ssislib.vacuum_validation import _finite

_MAX_ITEMS = 100_000


def _count(value: int, name: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f"{name} must be an integer >= {1 if positive else 0}")
    return value


def frame_arithmetic_state(
    frames: int,
    *,
    frames_per_second: float,
    reference_frames: int | None = None,
) -> dict[str, float | int | None]:
    """Seconds for ``frames`` and, optionally, the saving vs a reference.

    The frame rate is an explicit input because the timing definition
    (which frame starts/stops the clock, NTSC vs PAL rate) is part of the
    claim being checked, not a constant of this module.
    """
    count = _count(frames, "frames")
    fps = _finite(frames_per_second, "frames_per_second", positive=True)
    state: dict[str, float | int | None] = {
        "frames": count,
        "frames_per_second": fps,
        "seconds": count / fps,
        "reference_frames": None,
        "saved_frames": None,
        "saved_seconds": None,
        "frame_ratio": None,
    }
    if reference_frames is not None:
        reference = _count(reference_frames, "reference_frames", positive=True)
        state["reference_frames"] = reference
        state["saved_frames"] = reference - count
        state["saved_seconds"] = (reference - count) / fps
        state["frame_ratio"] = count / reference
    return state


def queue_overflow_state(
    capacity_bytes: int,
    *,
    item_sizes_bytes: Sequence[int] = (),
    queued_bytes: int | None = None,
) -> dict[str, int | bool | None]:
    """Overflow criterion for a fixed-capacity byte queue.

    Give either the queued item sizes (their sum is the load, and the first
    item crossing the boundary is located) or a bare ``queued_bytes`` total.
    Overflow is strict: a load exactly equal to the capacity fits.
    ``spill_start``/``spill_end`` delimit the byte range written past the
    queue into whatever neighbours it, ``[capacity, queued)``.
    """
    capacity = _count(capacity_bytes, "capacity_bytes", positive=True)
    sizes = list(item_sizes_bytes)
    if len(sizes) > _MAX_ITEMS:
        raise ValueError(f"item_sizes_bytes must hold at most {_MAX_ITEMS} items")
    sizes = [_count(size, f"item_sizes_bytes[{i}]") for i, size in enumerate(sizes)]
    if queued_bytes is not None and sizes:
        raise ValueError("give item_sizes_bytes or queued_bytes, not both")
    queued = sum(sizes) if queued_bytes is None else _count(queued_bytes, "queued_bytes")

    first_crossing: int | None = None
    running = 0
    for index, size in enumerate(sizes):
        running += size
        if running > capacity:
            first_crossing = index
            break
    overflow = max(0, queued - capacity)
    return {
        "capacity_bytes": capacity,
        "queued_bytes": queued,
        "item_count": len(sizes),
        "fits": overflow == 0,
        "overflow_bytes": overflow,
        "headroom_bytes": capacity - queued,
        "first_crossing_item": first_crossing,
        "spill_start": capacity if overflow else None,
        "spill_end": queued if overflow else None,
    }


def bound_sandwich_state(
    lower_bound: float,
    achieved: float,
) -> dict[str, float | bool]:
    """Gap between a proved lower bound and an achieved (upper) value.

    Optimality is proved exactly when the sandwich closes (gap == 0); a
    lower bound above the achieved value contradicts one of the two claims
    and is an error here, not a negative gap.
    """
    lower = _finite(lower_bound, "lower_bound")
    upper = _finite(achieved, "achieved")
    if lower > upper:
        raise ValueError("lower_bound must be <= achieved (claims contradict)")
    gap = upper - lower
    return {
        "lower_bound": lower,
        "achieved": upper,
        "gap": gap,
        "gap_ratio": gap / upper if upper != 0.0 else 0.0,
        "optimality_proved": gap == 0.0,
    }
