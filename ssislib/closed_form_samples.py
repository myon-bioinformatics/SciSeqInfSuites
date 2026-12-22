"""Sample a named scalar closed form along one argument (stdlib only).

The catalog only names existing reference functions. Each ordinate is the
owner's value at that abscissa. This module does not redraw the formula and
does not produce a figure.
"""

from __future__ import annotations

import math

from ssislib.math_primitives import first_order_relaxation
from ssislib.newton_cooling_reference import newton_cooling_temperature
from ssislib.orbital_speed_reference import circular_orbit_speed, escape_speed
from ssislib.vacuum_validation import _finite

MAX_STEPS = 240

__all__ = ("MAX_STEPS", "closed_form_names", "sample_closed_form")


def _relaxation(along, parameters):
    return first_order_relaxation(
        parameters["y0"], parameters["y_eq"], parameters["rate"], along,
    )


def _cooling(along, parameters):
    return newton_cooling_temperature(
        parameters["initial_k"],
        parameters["environment_k"],
        parameters["cooling_constant_per_s"],
        along,
    )


def _orbit(function):
    def evaluate(along, parameters):
        extra = {}
        if "gravitational_constant" in parameters:
            extra["gravitational_constant"] = parameters["gravitational_constant"]
        return function(parameters["central_mass_kg"], along, **extra)

    return evaluate


# along is the varied argument. required parameters stay fixed across the grid.
# optional parameters are omitted so the owning function keeps its default.
_CATALOG = {
    "first_order_relaxation": {
        "along": "t",
        "required": ("y0", "y_eq", "rate"),
        "optional": (),
        "evaluate": _relaxation,
    },
    "newton_cooling_temperature": {
        "along": "time_s",
        "required": ("initial_k", "environment_k", "cooling_constant_per_s"),
        "optional": (),
        "evaluate": _cooling,
    },
    "circular_orbit_speed": {
        "along": "radius_m",
        "required": ("central_mass_kg",),
        "optional": ("gravitational_constant",),
        "evaluate": _orbit(circular_orbit_speed),
    },
    "escape_speed": {
        "along": "radius_m",
        "required": ("central_mass_kg",),
        "optional": ("gravitational_constant",),
        "evaluate": _orbit(escape_speed),
    },
}


def closed_form_names():
    """Return the sampleable closed-form names in catalog order."""
    return tuple(_CATALOG)


def _grid(start, stop, steps):
    start = _finite(start, "start")
    stop = _finite(stop, "stop")
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be an integer in 1..{MAX_STEPS}")
    if start == stop:
        raise ValueError("start and stop must differ")
    abscissa = [start + (stop - start) * index / steps for index in range(steps + 1)]
    abscissa[0] = start
    abscissa[-1] = stop
    if not all(math.isfinite(value) for value in abscissa):
        raise ValueError("sample grid must stay finite")
    return abscissa


def sample_closed_form(name, *, start, stop, steps, parameters=None, along=None):
    """Return abscissa and ordinate samples of one catalogued closed form.

    ``steps`` is the interval count, so the grid has ``steps + 1`` points and
    includes both endpoints. A rejected owner input fails the whole sample.
    """
    if type(name) is not str or name not in _CATALOG:
        raise ValueError("unknown closed form")
    entry = _CATALOG[name]
    if along is None:
        along = entry["along"]
    if along != entry["along"]:
        raise ValueError(f"{name} varies {entry['along']}")
    if parameters is None:
        parameters = {}
    if type(parameters) is not dict:
        raise ValueError("parameters must be an object")
    allowed = set(entry["required"]) | set(entry["optional"])
    if set(parameters) - allowed:
        raise ValueError("unknown closed-form parameter")
    missing = [key for key in entry["required"] if key not in parameters]
    if missing:
        raise ValueError("missing closed-form parameter: " + ", ".join(missing))
    fixed = {key: _finite(parameters[key], key) for key in parameters}
    abscissa = _grid(start, stop, steps)
    ordinates = []
    for value in abscissa:
        ordinate = entry["evaluate"](value, fixed)
        ordinates.append(_finite(ordinate, name))
    return {
        "schema": "ssis-closed-form-samples/1",
        "name": name,
        "along": along,
        "steps": steps,
        "parameters": fixed,
        "x": abscissa,
        "y": ordinates,
    }
