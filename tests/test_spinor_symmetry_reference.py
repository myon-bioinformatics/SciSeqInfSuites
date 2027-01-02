"""Unit tests for ssislib.spinor_symmetry_reference."""

from __future__ import annotations

import math
import unittest

from ssislib.spinor_symmetry_reference import (
    bloch_vector_from_spinor,
    spinor_cyclic_interference,
    spinor_rotation_state,
)


class SpinorSymmetryReferenceTests(unittest.TestCase):
    def test_bloch_basis_states(self) -> None:
        b0 = bloch_vector_from_spinor(1.0, 0.0)
        self.assertAlmostEqual(b0["z"], 1.0, places=12)
        bp = bloch_vector_from_spinor(1.0, 1.0)
        self.assertAlmostEqual(bp["x"], 1.0, places=12)
        bi = bloch_vector_from_spinor(1.0, 1.0j)
        self.assertAlmostEqual(bi["y"], 1.0, places=12)

    def test_90_and_60_degree_rotations(self) -> None:
        r90 = spinor_rotation_state(1.0, 1.0, axis=(0.0, 0.0, 1.0), angle_rad=math.pi / 2.0)
        self.assertAlmostEqual(r90["bloch_out"]["x"], 0.0, places=12)
        self.assertAlmostEqual(r90["bloch_out"]["y"], 1.0, places=12)
        self.assertAlmostEqual(r90["bloch_out"]["norm"], 1.0, places=12)

        r60 = spinor_rotation_state(1.0, 1.0, axis=(0.0, 0.0, 1.0), angle_rad=math.pi / 3.0)
        self.assertAlmostEqual(r60["bloch_out"]["x"], 0.5, places=12)
        self.assertAlmostEqual(r60["bloch_out"]["y"], math.sqrt(3.0) * 0.5, places=12)

        rx = spinor_rotation_state(1.0, 0.0, axis=(1.0, 0.0, 0.0), angle_rad=math.pi / 2.0)
        self.assertAlmostEqual(rx["bloch_out"]["y"], -1.0, places=12)
        self.assertAlmostEqual(rx["bloch_out"]["z"], 0.0, places=12)

    def test_cyclic_interference_2pi_flip_and_4pi_revival(self) -> None:
        for n in (4, 6):
            flip = spinor_cyclic_interference(n, n)
            self.assertAlmostEqual(flip["overlap_real"], -1.0, places=12)
            self.assertAlmostEqual(flip["interference_intensity"], 0.0, places=12)
            self.assertTrue(flip["phase_flipped"])
            self.assertFalse(flip["revived"])

            revive = spinor_cyclic_interference(n, 2 * n)
            self.assertAlmostEqual(revive["overlap_real"], 1.0, places=12)
            self.assertAlmostEqual(revive["interference_intensity"], 1.0, places=12)
            self.assertTrue(revive["revived"])
            self.assertFalse(revive["phase_flipped"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bloch_vector_from_spinor(0.0, 0.0)
        with self.assertRaises(ValueError):
            spinor_rotation_state(1.0, 0.0, axis=(0.0, 0.0, 0.0), angle_rad=1.0)
        with self.assertRaises(ValueError):
            spinor_rotation_state(1.0, 0.0, angle_rad=math.nan)
        with self.assertRaises(ValueError):
            spinor_cyclic_interference(0, 1)


if __name__ == "__main__":
    unittest.main()
