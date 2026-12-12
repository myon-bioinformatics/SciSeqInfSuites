"""Regression for the phase and relaxation conventions of unit-spin precession."""

import math
import unittest

from ssislib.spin_precession_reference import spin_precession_state


class SpinPrecessionConventionTest(unittest.TestCase):
    def test_positive_larmor_phase_under_damping(self) -> None:
        for alpha in (0.0, 0.1):
            with self.subTest(alpha=alpha):
                state = spin_precession_state(math.pi / 4, damping_alpha=alpha)
                self.assertAlmostEqual(state["mx"], 0.0, places=10)
                self.assertGreater(state["my"], 0.0)
