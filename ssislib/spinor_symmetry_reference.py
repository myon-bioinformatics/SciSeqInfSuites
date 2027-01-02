"""Closed-form spin-1/2 C^2 spinor rotation, Bloch expectation, and 2π/4π cyclic interference.

Pure analytic reference (stdlib only), reusing ``ssislib.vacuum_validation._finite``:
- Exact Bloch vector ``b = ψ† σ ψ`` for a normalized C^2 spinor ``(α, β)``.
- Exact SU(2) spin-1/2 rotation ``U(n, θ) = cos(θ/2) I - i sin(θ/2) (n · σ)``.
- Exact cyclic interference under ``k`` steps of a ``360°/n`` rotation, exhibiting the
  fermionic sign flip (``overlap = -1, intensity = 0``) at ``360°`` (``k = n``) and
  full revival (``overlap = +1, intensity = 1``) at ``720°`` (``k = 2n``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ssislib.vacuum_validation import _finite

__all__ = (
    "bloch_vector_from_spinor",
    "spinor_rotation_state",
    "spinor_cyclic_interference",
)


def _clean_float(val: float) -> float:
    if abs(val) < 1e-15:
        return 0.0
    return val


def _check_complex(value: object, name: str) -> complex:
    if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
        raise ValueError(f"{name} must be a finite numeric value, got {value!r}")
    z = complex(value)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return z


def _normalize_spinor(alpha: complex, beta: complex) -> tuple[complex, complex]:
    a = _check_complex(alpha, "alpha")
    b = _check_complex(beta, "beta")
    norm = math.sqrt(a.real * a.real + a.imag * a.imag + b.real * b.real + b.imag * b.imag)
    if norm <= 1e-15:
        raise ValueError("spinor (alpha, beta) must be non-zero")
    return (a / norm, b / norm)


def _normalize_axis(axis: Sequence[float]) -> tuple[float, float, float]:
    if isinstance(axis, (str, bytes)) or not isinstance(axis, Sequence) or len(axis) != 3:
        raise ValueError("axis must be a 3-sequence of finite real numbers")
    nx = _finite(axis[0], "axis[0]")
    ny = _finite(axis[1], "axis[1]")
    nz = _finite(axis[2], "axis[2]")
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm <= 1e-15:
        raise ValueError("axis must be non-zero")
    return (nx / norm, ny / norm, nz / norm)


def _bloch(a: complex, b: complex) -> dict[str, float]:
    ab = a.conjugate() * b
    bx = _clean_float(2.0 * ab.real)
    by = _clean_float(2.0 * ab.imag)
    bz = _clean_float((a.real * a.real + a.imag * a.imag) - (b.real * b.real + b.imag * b.imag))
    return {
        "x": bx,
        "y": by,
        "z": bz,
        "norm": math.sqrt(bx * bx + by * by + bz * bz),
    }


def bloch_vector_from_spinor(alpha: complex, beta: complex) -> dict[str, float]:
    """Return the normalized Bloch vector ``ψ† σ ψ`` for a non-zero C^2 spinor."""
    a, b = _normalize_spinor(alpha, beta)
    return _bloch(a, b)


def spinor_rotation_state(
    alpha: complex,
    beta: complex,
    *,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    angle_rad: float,
) -> dict[str, object]:
    """Apply exact SU(2) spin-1/2 rotation ``U(n, θ)`` to a C^2 spinor."""
    a, b = _normalize_spinor(alpha, beta)
    nx, ny, nz = _normalize_axis(axis)
    theta = _finite(angle_rad, "angle_rad")
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)

    u00 = complex(c, -s * nz)
    u01 = complex(-s * ny, -s * nx)
    u10 = complex(s * ny, -s * nx)
    u11 = complex(c, s * nz)

    a_out = u00 * a + u01 * b
    b_out = u10 * a + u11 * b
    overlap = a.conjugate() * a_out + b.conjugate() * b_out
    fidelity = overlap.real * overlap.real + overlap.imag * overlap.imag

    return {
        "schema": "ssis-spinor-rotation/1",
        "angle_rad": theta,
        "angle_deg": math.degrees(theta),
        "axis": [nx, ny, nz],
        "spinor_in": [[_clean_float(a.real), _clean_float(a.imag)], [_clean_float(b.real), _clean_float(b.imag)]],
        "spinor_out": [[_clean_float(a_out.real), _clean_float(a_out.imag)], [_clean_float(b_out.real), _clean_float(b_out.imag)]],
        "bloch_in": _bloch(a, b),
        "bloch_out": _bloch(a_out, b_out),
        "overlap_real": _clean_float(overlap.real),
        "overlap_imag": _clean_float(overlap.imag),
        "fidelity": _clean_float(fidelity),
    }


def spinor_cyclic_interference(
    n: int,
    k_steps: int,
    *,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    alpha: complex = 1.0,
    beta: complex = 0.0,
) -> dict[str, object]:
    """Evaluate interference after ``k_steps`` applications of a ``360°/n`` SU(2) spinor rotation."""
    if type(n) is not int or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    if type(k_steps) is not int:
        raise ValueError(f"k_steps must be an integer, got {k_steps!r}")
    angle_rad = math.tau * k_steps / n
    rot = spinor_rotation_state(alpha, beta, axis=axis, angle_rad=angle_rad)
    ov_r = float(rot["overlap_real"])  # type: ignore[arg-type]
    ov_i = float(rot["overlap_imag"])  # type: ignore[arg-type]
    intensity = 0.25 * ((1.0 + ov_r) ** 2 + ov_i * ov_i)
    return {
        "schema": "ssis-spinor-interference/1",
        "n": n,
        "k_steps": k_steps,
        "angle_deg": 360.0 * k_steps / n,
        "overlap_real": ov_r,
        "overlap_imag": ov_i,
        "interference_intensity": _clean_float(intensity),
        "phase_flipped": (k_steps % (2 * n)) == n,
        "revived": (k_steps % (2 * n)) == 0,
    }
