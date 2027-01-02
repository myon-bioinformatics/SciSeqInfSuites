"""Unit tests for ssislib.polygonal_chain_tension_reference (#1118)."""

import math
import unittest

from ssislib.polygonal_chain_tension_reference import (
    polygonal_chain_tension,
    polygonal_chain_tension_ladder,
)
from ssislib.spherical_dome_membrane_reference import (
    spherical_dome_membrane_from_surface_load,
)


class PolygonalChainTensionTests(unittest.TestCase):
    def test_octagon_hand_values(self) -> None:
        # a = 10 m, h = 1000 N/m: continuous T = 10 kN, octagon
        # amplification (pi/8)/sin(pi/8) = 1.026172...
        result = polygonal_chain_tension(
            parallel_radius_m=10.0,
            radial_line_load_n_per_m=1000.0,
            sides=8,
        )
        self.assertAlmostEqual(
            result["continuous_ring_tension_n"], 10_000.0, places=9)
        self.assertAlmostEqual(
            result["amplification_ratio"],
            (math.pi / 8) / math.sin(math.pi / 8), places=12)
        self.assertAlmostEqual(
            result["segment_tension_n"], 10_261.72, delta=0.01)
        self.assertAlmostEqual(
            result["vertex_force_n"], 1000.0 * 2 * math.pi * 10 / 8,
            places=9)
        # Vertex equilibrium: 2 T_seg sin(pi/n) balances the vertex force.
        self.assertAlmostEqual(
            2 * result["segment_tension_n"] * math.sin(math.pi / 8),
            result["vertex_force_n"], places=6)
        self.assertAlmostEqual(
            result["chord_length_m"], 20 * math.sin(math.pi / 8), places=12)
        self.assertAlmostEqual(
            result["sagitta_m"], 10 * (1 - math.cos(math.pi / 8)), places=12)
        self.assertEqual(result["regime"], "tension")

    def test_square_and_circular_limit(self) -> None:
        square = polygonal_chain_tension(sides=4)
        self.assertAlmostEqual(
            square["amplification_ratio"], 1.1107, delta=1e-4)
        many = polygonal_chain_tension(sides=360)
        self.assertAlmostEqual(many["amplification_ratio"], 1.0, delta=1e-4)
        self.assertGreater(many["amplification_ratio"], 1.0)

    def test_ladder_amplification_decreases_with_sides(self) -> None:
        ladder = polygonal_chain_tension_ladder()
        ratios = [row["amplification_ratio"] for row in ladder["rows"]]
        self.assertEqual(
            [row["sides"] for row in ladder["rows"]], [4, 6, 8, 12, 24, 96])
        self.assertTrue(all(x > y for x, y in zip(ratios, ratios[1:])))
        self.assertTrue(all(ratio > 1.0 for ratio in ratios))

    def test_membrane_ring_tension_converts_to_octagon_segment(self) -> None:
        # Spherical shell R = 10 m, q = 8000 N/m2 at phi = 60 degrees:
        # the membrane ring tension feeds h = T / a, and the octagon
        # segment must exceed the continuous tension by the ratio.
        state = spherical_dome_membrane_from_surface_load(
            math.pi / 3, radius_m=10.0,
            surface_load_newtons_per_square_meter=8000.0)
        a = state["parallel_radius_m"]
        result = polygonal_chain_tension(
            parallel_radius_m=a,
            radial_line_load_n_per_m=state["ring_tension_n"] / a,
            sides=8,
        )
        self.assertAlmostEqual(
            result["continuous_ring_tension_n"],
            state["ring_tension_n"], places=6)
        self.assertAlmostEqual(
            result["segment_tension_n"],
            state["ring_tension_n"] * result["amplification_ratio"],
            places=6)
        self.assertGreater(
            result["segment_tension_n"], state["ring_tension_n"])

    def test_sign_and_zero_regimes(self) -> None:
        inward = polygonal_chain_tension(radial_line_load_n_per_m=-500.0)
        self.assertEqual(inward["regime"], "compression")
        self.assertLess(inward["segment_tension_n"], 0.0)
        zero = polygonal_chain_tension(radial_line_load_n_per_m=0.0)
        self.assertEqual(zero["regime"], "zero")
        self.assertEqual(zero["segment_tension_n"], 0.0)

    def test_invalid_inputs_raise(self) -> None:
        for kwargs in (
            {"parallel_radius_m": 0.0},
            {"parallel_radius_m": -1.0},
            {"radial_line_load_n_per_m": math.inf},
            {"sides": 2},
            {"sides": 361},
            {"sides": 8.0},
            {"sides": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    polygonal_chain_tension(**kwargs)
        with self.assertRaises(ValueError):
            polygonal_chain_tension_ladder(side_counts=())


if __name__ == "__main__":
    unittest.main()
