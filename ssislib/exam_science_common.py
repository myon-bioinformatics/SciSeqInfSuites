"""Shared constants and validation for generalized exam-science reference models.

Wave modules (``ssislib/exam_science_wave_*.py``) import from here so adding a
wave never edits ``ssislib/exam_science_catalog.py``; the catalog discovers
and registers wave modules automatically.
"""

from typing import Any

G_GRAV = 6.67430e-11
E_CHARGE = 1.602176634e-19
M_ELECTRON = 9.1093837015e-31
H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
R_GAS = 8.31446261815324
RYDBERG_EV = 13.605693122994


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value
