"""Scientific acceptance of rotation→line mechanism closed-form kinematics."""

import math
import unittest

from ssislib.rotation_line_mechanisms_reference import (
    cardan_gear_geometry,
    hoeken_coupler_point,
    oldham_coupling_state,
    scissor_lazy_tong_height,
)


class RotationLineMechanismsReferenceTests(unittest.TestCase):
    def test_oldham_one_to_one_and_mid_orbit(self) -> None:
        e = 0.04
        for theta in (0.0, math.pi / 4, math.pi / 2, math.pi):
            state = oldham_coupling_state(theta, shaft_offset_m=e)
            self.assertAlmostEqual(state["theta_out_rad"], theta, places=15)
            self.assertAlmostEqual(state["angular_ratio"], 1.0, places=15)
            self.assertAlmostEqual(state["mid_disc_orbit_radius_m"], e / 2.0, places=15)
            r = math.hypot(state["mid_disc_x_m"], state["mid_disc_y_m"])
            self.assertAlmostEqual(r, e / 2.0, places=12)

    def test_scissor_height_formula(self) -> None:
        n = 3
        length = 0.2
        theta = math.pi / 6
        res = scissor_lazy_tong_height(theta, link_length_m=length, pair_count=n)
        self.assertAlmostEqual(res["height_m"], n * length * math.sin(theta), places=15)
        self.assertAlmostEqual(res["bay_width_m"], length * math.cos(theta), places=15)
        collapsed = scissor_lazy_tong_height(0.0, link_length_m=length, pair_count=n)
        self.assertAlmostEqual(collapsed["height_m"], 0.0, places=15)

    def test_hoeken_link_lengths_and_finite_coupler(self) -> None:
        a = 1.0
        pt = hoeken_coupler_point(math.pi / 2, crank_m=a)
        self.assertAlmostEqual(pt["crank_m"], 1.0, places=15)
        self.assertAlmostEqual(pt["coupler_m"], 2.5, places=15)
        self.assertAlmostEqual(pt["rocker_m"], 2.5, places=15)
        self.assertAlmostEqual(pt["ground_m"], 2.0, places=15)
        self.assertTrue(math.isfinite(pt["coupler_x_m"]))
        self.assertTrue(math.isfinite(pt["coupler_y_m"]))
        # Default tracing point is past C: P = B + 2 (C - B).
        px = pt["joint_b_x_m"] + 2.0 * (pt["joint_c_x_m"] - pt["joint_b_x_m"])
        py = pt["joint_b_y_m"] + 2.0 * (pt["joint_c_y_m"] - pt["joint_b_y_m"])
        self.assertAlmostEqual(pt["coupler_x_m"], px, places=12)
        self.assertAlmostEqual(pt["coupler_y_m"], py, places=12)
        # Link lengths conserved: |B-C| = coupler, |O2-C| with O2 at (d,0) = rocker.
        bc = math.hypot(pt["joint_c_x_m"] - pt["joint_b_x_m"], pt["joint_c_y_m"] - pt["joint_b_y_m"])
        self.assertAlmostEqual(bc, pt["coupler_m"], places=9)
        o2c = math.hypot(pt["joint_c_x_m"] - pt["ground_m"], pt["joint_c_y_m"])
        self.assertAlmostEqual(o2c, pt["rocker_m"], places=9)

    def test_hoeken_approximate_straight_segment(self) -> None:
        # Classic Hoeken near-constant-y stroke for crank in [π/2, 3π/2].
        ys = []
        for deg in range(120, 241, 5):
            pt = hoeken_coupler_point(math.radians(deg), crank_m=1.0)
            ys.append(pt["coupler_y_m"])
        self.assertLess(max(ys) - min(ys), 0.02)
        self.assertAlmostEqual(sum(ys) / len(ys), 4.0, delta=0.01)

    def test_cardan_gear_half_radius(self) -> None:
        geo = cardan_gear_geometry(ring_pitch_radius_m=0.1)
        self.assertAlmostEqual(geo["pinion_pitch_radius_m"], 0.05, places=15)
        self.assertAlmostEqual(geo["center_orbit_radius_m"], 0.05, places=15)
        self.assertAlmostEqual(geo["internal_teeth_ratio"], 2.0, places=15)
        self.assertEqual(geo["traces_ring_diameter"], 1.0)

    def test_invalid_domains(self) -> None:
        with self.assertRaises(ValueError):
            oldham_coupling_state(0.0, shaft_offset_m=0.0)
        with self.assertRaises(ValueError):
            scissor_lazy_tong_height(-0.1)
        with self.assertRaises(ValueError):
            scissor_lazy_tong_height(0.1, pair_count=0)
        with self.assertRaises(ValueError):
            hoeken_coupler_point(0.0, assembly=0)
        with self.assertRaises(ValueError):
            cardan_gear_geometry(ring_pitch_radius_m=-1.0)


if __name__ == "__main__":
    unittest.main()
