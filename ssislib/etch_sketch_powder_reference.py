"""Closed-form analytic reference for discrete Etch A Sketch aluminum-powder shake-erase decay.

🧪 ``etch_powder_decay_state`` is one trace's visibility after n shakes; 🗺️ ``etch_powder_field_state``
is the same law on a 2D grid of glass cells, with the wall cells and carve times kept apart (#685).
"""

import math
from typing import Any, Iterable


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


def etch_powder_field_state(
    carved_cells: Iterable[tuple[int, int, int]],
    *,
    columns: int,
    rows: int,
    shake_steps: int,
    erase_fraction: float = 0.2,
    initial_visibility: float = 1.0,
    residual_floor: float = 0.0,
) -> dict[str, Any]:
    """Return the analytic 2D powder field after ``shake_steps`` shakes.

    🗺️ ``carved_cells`` holds ``(column, row, shakes_before)``: the stylus bared that glass cell after
    ``shakes_before`` shakes had happened, so the cell has since seen ``shake_steps - shakes_before``
    of them. A cell carved again keeps its latest carve (fresh powder is scraped off once more).
    🧱 Boundary conditions: the frame is closed (no powder enters or leaves through the walls) and a
    shake recoats every cell by the same fraction, so a wall cell decays exactly like an interior one
    and every cell keeps visibility + coverage = 1. A cell outside the glass is a contract error.
    📉 ``residual_ratio`` is the carved cells' visibility over their visibility when carved (1.0 when
    nothing is carved); with one carve time it equals the scalar law's ratio.
    """
    for name, value in (("columns", columns), ("rows", rows)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    if isinstance(shake_steps, bool) or not isinstance(shake_steps, int) or shake_steps < 0:
        raise ValueError(f"shake_steps must be an int >= 0, got {shake_steps!r}")
    v0 = _validate_unit_interval("initial_visibility", initial_visibility)

    latest: dict[tuple[int, int], int] = {}
    for cell in carved_cells:
        if not isinstance(cell, tuple) or len(cell) != 3:
            raise ValueError(f"each carved cell is (column, row, shakes_before), got {cell!r}")
        col, row, before = cell
        limits = (("column", col, columns), ("row", row, rows), ("shakes_before", before, shake_steps + 1))
        for name, value, high in limits:
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < high:
                raise ValueError(f"{name} must be an int in [0, {high}), got {value!r}")
        latest[(col, row)] = max(before, latest.get((col, row), before))

    visibility = [[0.0] * columns for _ in range(rows)]
    wall = 0
    for (col, row), before in latest.items():
        visibility[row][col] = etch_powder_decay_state(
            shake_steps - before,
            erase_fraction=erase_fraction,
            initial_visibility=v0,
            residual_floor=residual_floor,
        )["trace_visibility"]
        wall += col in (0, columns - 1) or row in (0, rows - 1)

    coverage = [[1.0 - v for v in line] for line in visibility]
    carved_total = sum(visibility[row][col] for col, row in latest)
    return {
        "columns": columns,
        "rows": rows,
        "shake_steps": shake_steps,
        "visibility": visibility,
        "powder_coverage": coverage,
        "carved_cells": len(latest),
        "wall_cells": wall,
        "residual_ratio": carved_total / (len(latest) * v0) if latest and v0 > 0.0 else 1.0,
        "powder_mass": sum(map(sum, coverage)),
        "conservation_sum": sum(map(sum, visibility)) + sum(map(sum, coverage)),
    }
