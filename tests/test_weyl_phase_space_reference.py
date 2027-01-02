"""Tests for ssislib.weyl_phase_space_reference (positive and negative cases)."""

from __future__ import annotations

import math

import pytest

from ssislib.weyl_phase_space_reference import (
    harper_hofstadter_invariants,
    magnetic_translation_algebra,
    qudit_clock_shift_spectrum,
)


@pytest.mark.parametrize(
    ("d", "flux_p", "expected_q", "expected_ring"),
    [
        (2, 1, 2, "real"),
        (3, 1, 3, "eisenstein"),
        (4, 1, 4, "gaussian"),
        (6, 1, 6, "eisenstein"),
        (6, 2, 3, "eisenstein"),
        (6, 3, 2, "real"),
        (5, 1, 5, "cyclotomic"),
    ],
)
def test_magnetic_translation_algebra(d: int, flux_p: int, expected_q: int, expected_ring: str) -> None:
    res = magnetic_translation_algebra(d, flux_p)
    assert res["schema"] == "ssis-magnetic-translation/1"
    assert res["reduced_denominator"] == expected_q
    assert res["magnetic_unit_cell_sites"] == expected_q
    assert res["ring_family"] == expected_ring
    assert math.isclose(float(res["phase_rad"]), math.tau * (flux_p % d) / d, abs_tol=1e-15)
    re, im = res["phase_complex"]  # type: ignore[misc]
    assert math.isclose(math.hypot(re, im), 1.0, abs_tol=1e-15)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 6])
def test_qudit_clock_shift_spectrum(d: int) -> None:
    res = qudit_clock_shift_spectrum(d, hopping_ev=-1.0)
    assert res["schema"] == "ssis-qudit-clock-shift/1"
    assert res["fourier_dual"] is True
    assert len(res["levels_by_k"]) == d
    expected_trace = -2.0 if d == 1 else 0.0
    assert math.isclose(float(res["trace_ev"]), expected_trace, abs_tol=1e-12)
    if d >= 2:
        assert float(res["bandwidth_ev"]) > 0.0


def test_harper_hofstadter_invariants_exact_moments() -> None:
    for d in (3, 4, 6):
        res = harper_hofstadter_invariants(d, flux_p=1, kx=0.25, ky=-0.4, hopping_ev=1.5)
        assert res["schema"] == "ssis-harper-hofstadter/1"
        assert float(res["hermitian_error"]) < 1e-12
        assert math.isclose(float(res["trace_ev"]), 0.0, abs_tol=1e-12)
        expected_h2 = 4.0 * d * (1.5**2)
        assert math.isclose(float(res["trace_h2_ev2"]), expected_h2, rel_tol=1e-12, abs_tol=1e-12)

    # Verify d == 2 combines both forward and backward periodic neighbors cleanly.
    res2 = harper_hofstadter_invariants(2, flux_p=1, kx=0.0, ky=0.0, hopping_ev=1.0)
    assert float(res2["hermitian_error"]) < 1e-12
    assert math.isclose(float(res2["trace_ev"]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(res2["trace_h2_ev2"]), 16.0, abs_tol=1e-12)


def test_negative_inputs() -> None:
    for bad_d in (0, -2, True):
        with pytest.raises(ValueError):
            magnetic_translation_algebra(bad_d)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            qudit_clock_shift_spectrum(bad_d)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        harper_hofstadter_invariants(1)
    with pytest.raises(ValueError):
        magnetic_translation_algebra(4, flux_p=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        qudit_clock_shift_spectrum(4, hopping_ev=float("nan"))
    with pytest.raises(ValueError):
        harper_hofstadter_invariants(4, kx=float("inf"))
