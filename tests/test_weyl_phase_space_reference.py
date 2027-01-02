"""Tests for ssislib.weyl_phase_space_reference (stdlib unittest only)."""

from __future__ import annotations

import math
import unittest

from ssislib.weyl_phase_space_reference import (
    harper_hofstadter_invariants,
    magnetic_translation_algebra,
    qudit_clock_shift_spectrum,
)


class WeylPhaseSpaceReferenceTests(unittest.TestCase):
    def test_magnetic_translation_algebra(self) -> None:
        cases = (
            (2, 1, 2, "real"),
            (3, 1, 3, "eisenstein"),
            (4, 1, 4, "gaussian"),
            (6, 1, 6, "eisenstein"),
            (6, 2, 3, "eisenstein"),
            (6, 3, 2, "real"),
            (5, 1, 5, "cyclotomic"),
        )
        for d, flux_p, expected_q, expected_ring in cases:
            with self.subTest(d=d, flux_p=flux_p):
                res = magnetic_translation_algebra(d, flux_p)
                self.assertEqual(res["schema"], "ssis-magnetic-translation/1")
                self.assertEqual(res["reduced_denominator"], expected_q)
                self.assertEqual(res["magnetic_unit_cell_sites"], expected_q)
                self.assertEqual(res["ring_family"], expected_ring)
                self.assertTrue(
                    math.isclose(float(res["phase_rad"]), math.tau * (flux_p % d) / d, abs_tol=1e-15)
                )
                re, im = res["phase_complex"]  # type: ignore[misc]
                self.assertTrue(math.isclose(math.hypot(re, im), 1.0, abs_tol=1e-15))

    def test_qudit_clock_shift_spectrum(self) -> None:
        for d in (1, 2, 3, 4, 6):
            with self.subTest(d=d):
                res = qudit_clock_shift_spectrum(d, hopping_ev=-1.0)
                self.assertEqual(res["schema"], "ssis-qudit-clock-shift/1")
                self.assertIs(res["fourier_dual"], True)
                self.assertEqual(len(res["levels_by_k"]), d)
                expected_trace = -2.0 if d == 1 else 0.0
                self.assertTrue(math.isclose(float(res["trace_ev"]), expected_trace, abs_tol=1e-12))
                if d >= 2:
                    self.assertGreater(float(res["bandwidth_ev"]), 0.0)

    def test_harper_hofstadter_invariants_exact_moments(self) -> None:
        for d in (3, 4, 6):
            with self.subTest(d=d):
                res = harper_hofstadter_invariants(d, flux_p=1, kx=0.25, ky=-0.4, hopping_ev=1.5)
                self.assertEqual(res["schema"], "ssis-harper-hofstadter/1")
                self.assertLess(float(res["hermitian_error"]), 1e-12)
                self.assertTrue(math.isclose(float(res["trace_ev"]), 0.0, abs_tol=1e-12))
                expected_h2 = 4.0 * d * (1.5**2)
                self.assertTrue(
                    math.isclose(float(res["trace_h2_ev2"]), expected_h2, rel_tol=1e-12, abs_tol=1e-12)
                )

        # Verify d == 2 combines both forward and backward periodic neighbors cleanly.
        res2 = harper_hofstadter_invariants(2, flux_p=1, kx=0.0, ky=0.0, hopping_ev=1.0)
        self.assertLess(float(res2["hermitian_error"]), 1e-12)
        self.assertTrue(math.isclose(float(res2["trace_ev"]), 0.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(float(res2["trace_h2_ev2"]), 16.0, abs_tol=1e-12))

    def test_negative_inputs(self) -> None:
        for bad_d in (0, -2, True):
            with self.assertRaises(ValueError):
                magnetic_translation_algebra(bad_d)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                qudit_clock_shift_spectrum(bad_d)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            harper_hofstadter_invariants(1)
        with self.assertRaises(ValueError):
            magnetic_translation_algebra(4, flux_p=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            qudit_clock_shift_spectrum(4, hopping_ev=float("nan"))
        with self.assertRaises(ValueError):
            harper_hofstadter_invariants(4, kx=float("inf"))


if __name__ == "__main__":
    unittest.main()
