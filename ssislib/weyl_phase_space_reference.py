"""Closed-form magnetic translation, qudit clock/shift spectra, and Harper-Hofstadter invariants (stdlib only).

Physics reference layer paired with:
- Aoi ``grouplib.heisenberg`` (exact Weyl-Heisenberg algebra and commutation checks)
- FluidFullSpeedSimulation ``fluidlib.weyl_phase_space_sim`` (discrete holonomy and RK4 Harper walk)
"""

from __future__ import annotations

import cmath
import math

__all__ = (
    "magnetic_translation_algebra",
    "qudit_clock_shift_spectrum",
    "harper_hofstadter_invariants",
)


def _clean_float(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _check_int(value: object, name: str, *, low: int | None = None, high: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if low is not None and value < low:
        raise ValueError(f"{name} must be >= {low}, got {value}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be <= {high}, got {value}")
    return value


def _check_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return _clean_float(out)


def _ring_family(q: int) -> str:
    if q in (1, 2):
        return "real"
    if q in (3, 6):
        return "eisenstein"
    if q == 4:
        return "gaussian"
    return "cyclotomic"


def magnetic_translation_algebra(d: int, flux_p: int = 1) -> dict[str, object]:
    """Return reduced magnetic-unit-cell parameters and Peierls phase for flux ``flux_p / d``."""
    dim = _check_int(d, "d", low=1)
    p = _check_int(flux_p, "flux_p")

    g = math.gcd(abs(p), dim)
    q = dim // g
    p_red = (p // g) % q
    flux_fraction = _clean_float(p / dim)
    phase_rad = _clean_float(math.tau * (p % dim) / dim)
    phase_complex = (
        _clean_float(math.cos(phase_rad)),
        _clean_float(math.sin(phase_rad)),
    )
    return {
        "schema": "ssis-magnetic-translation/1",
        "d": dim,
        "flux_p": p,
        "gcd": g,
        "reduced_numerator": p_red,
        "reduced_denominator": q,
        "flux_fraction": flux_fraction,
        "phase_rad": phase_rad,
        "phase_complex": phase_complex,
        "magnetic_unit_cell_sites": q,
        "ring_family": _ring_family(q),
    }


def qudit_clock_shift_spectrum(d: int, hopping_ev: float = -1.0) -> dict[str, object]:
    """Return closed-form eigenvalues of hermitian clock/shift operators ``t(Z+Z†)`` and ``t(X+X†)``."""
    dim = _check_int(d, "d", low=1)
    t = _check_real(hopping_ev, "hopping_ev")

    levels_by_k = [_clean_float(2.0 * t * math.cos(math.tau * k / dim)) for k in range(dim)]
    sorted_levels = sorted(levels_by_k)
    trace_ev = _clean_float(sum(levels_by_k))
    bandwidth_ev = _clean_float(sorted_levels[-1] - sorted_levels[0])
    return {
        "schema": "ssis-qudit-clock-shift/1",
        "d": dim,
        "hopping_ev": t,
        "levels_by_k": levels_by_k,
        "sorted_levels_ev": sorted_levels,
        "trace_ev": trace_ev,
        "bandwidth_ev": bandwidth_ev,
        "fourier_dual": True,
    }


def harper_hofstadter_invariants(
    d: int,
    flux_p: int = 1,
    kx: float = 0.0,
    ky: float = 0.0,
    hopping_ev: float = 1.0,
) -> dict[str, object]:
    """Return exact matrix trace, ``Tr(H^2)``, hermiticity residual, and Chambers modulation."""
    dim = _check_int(d, "d", low=2, high=128)
    p = _check_int(flux_p, "flux_p")
    kx_val = _check_real(kx, "kx")
    ky_val = _check_real(ky, "ky")
    t = _check_real(hopping_ev, "hopping_ev")

    mat = [[0.0j for _ in range(dim)] for _ in range(dim)]
    hop_fwd = cmath.rect(t, kx_val)
    hop_bwd = cmath.rect(t, -kx_val)
    for j in range(dim):
        mat[j][j] += complex(2.0 * t * math.cos(ky_val + math.tau * p * j / dim), 0.0)
        # Use += so d == 2 combines both forward and backward periodic neighbors cleanly.
        mat[j][(j + 1) % dim] += hop_fwd
        mat[j][(j - 1) % dim] += hop_bwd

    hermitian_error = max(
        abs(mat[i][j] - mat[j][i].conjugate()) for i in range(dim) for j in range(dim)
    )
    trace_ev = _clean_float(sum(mat[j][j].real for j in range(dim)))
    trace_h2 = _clean_float(sum(mat[i][j].real ** 2 + mat[i][j].imag ** 2 for i in range(dim) for j in range(dim)))
    chambers = _clean_float(2.0 * (t**dim) * (math.cos(dim * kx_val) + math.cos(dim * ky_val)))
    return {
        "schema": "ssis-harper-hofstadter/1",
        "d": dim,
        "flux_p": p,
        "kx": kx_val,
        "ky": ky_val,
        "hopping_ev": t,
        "trace_ev": trace_ev,
        "trace_h2_ev2": trace_h2,
        "chambers_modulation": chambers,
        "hermitian_error": hermitian_error,
    }
