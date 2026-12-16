"""Tests for simulated annealing, placement objective, and PathFinder congestion routing."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

from ssislib import optimization_primitives as opt


class OptimizationPrimitivesTests(unittest.TestCase):
    def test_simulated_annealing_escapes_local_minimum_and_is_deterministic(self):
        # Double-well discrete landscape: local min at x=2 (E=1.0), global min at x=10 (E=0.0),
        # separated by a barrier of height E=5.0 at x=6.
        def energy(x: int) -> float:
            if x == 10:
                return 0.0
            if x == 2:
                return 1.0
            if x == 6:
                return 5.0
            return min(abs(x - 2) * 0.8 + 1.0, abs(x - 10) * 0.8)

        def neighbor(x: int, rng) -> int:
            step = rng.choice((-1, 1))
            return max(0, min(12, x + step))

        res1 = opt.simulated_annealing(
            2,
            energy,
            neighbor,
            steps=1200,
            t_initial=5.0,
            t_final=0.02,
            seed=42,
            record_history=True,
            history_stride=100,
        )
        res2 = opt.simulated_annealing(
            2,
            energy,
            neighbor,
            steps=1200,
            t_initial=5.0,
            t_final=0.02,
            seed=42,
            record_history=True,
            history_stride=100,
        )
        self.assertEqual(res1, res2)
        self.assertEqual(res1["best_state"], 10)
        self.assertEqual(res1["best_energy"], 0.0)
        self.assertGreater(res1["uphill_accepted_count"], 0)
        self.assertEqual(res1["accepted_count"] + res1["rejected_count"], 1200)
        self.assertEqual(res1["history"][0]["step"], 0)
        self.assertEqual(res1["history"][-1]["step"], 1200)
        best_series = [row["best_energy"] for row in res1["history"]]
        self.assertEqual(best_series, sorted(best_series, reverse=True))

        # Linear, logarithmic, and custom callable schedules.
        for sched in ("linear", "logarithmic", lambda k: 1.0 / (1.0 + 0.05 * k)):
            out = opt.simulated_annealing(2, energy, neighbor, steps=120, t_initial=2.0, t_final=0.01, schedule=sched, seed=7)
            self.assertLessEqual(out["best_energy"], 1.0)

    def test_placement_energy_and_annealing_layout_optimization(self):
        # Two overlapping components at the origin connected to opposite corners.
        initial = {"U1": (4.0, 4.0), "U2": (4.0, 4.0), "P1": (0.0, 4.0), "P2": (8.0, 4.0)}
        edges = [("P1", "U1"), ("U1", "U2"), ("U2", "P2")]
        radii = {"U1": 1.0, "U2": 1.0, "P1": 0.5, "P2": 0.5}
        bounds = ((0.0, 0.0), (8.0, 8.0))

        e0 = opt.placement_energy(
            initial,
            edges,
            wirelength_weight=1.0,
            overlap_weight=20.0,
            radii=radii,
            bounds=bounds,
        )

        def move(state, rng):
            nxt = dict(state)
            key = rng.choice(("U1", "U2"))
            x, y = nxt[key]
            nxt[key] = (
                max(1.0, min(7.0, x + rng.uniform(-0.8, 0.8))),
                max(1.0, min(7.0, y + rng.uniform(-0.8, 0.8))),
            )
            return nxt

        solved = opt.simulated_annealing(
            initial,
            lambda s: opt.placement_energy(s, edges, wirelength_weight=1.0, overlap_weight=20.0, radii=radii, bounds=bounds),
            move,
            steps=400,
            t_initial=5.0,
            t_final=0.02,
            seed=11,
        )
        self.assertLess(solved["best_energy"], e0)
        u1, u2 = solved["best_state"]["U1"], solved["best_state"]["U2"]
        self.assertGreater(math.hypot(u1[0] - u2[0], u1[1] - u2[1]), 1.5)

        # Manhattan metric and explicit edge weight check.
        m_energy = opt.placement_energy({"A": (0.0, 0.0), "B": (3.0, 4.0)}, [("A", "B", 2.0)], metric="manhattan")
        self.assertEqual(m_energy, 14.0)

    def test_grid_graph_and_shortest_path_dijkstra_vs_astar(self):
        g = opt.grid_graph(5, 5, blocked=[(2, 1), (2, 2), (2, 3)])
        d_path, d_cost = opt.shortest_path(g["adjacency"], (0, 2), (4, 2))
        a_path, a_cost = opt.shortest_path(
            g["adjacency"],
            (0, 2),
            (4, 2),
            heuristic=lambda u, v: abs(u[0] - v[0]) + abs(u[1] - v[1]),
        )
        self.assertEqual(d_cost, a_cost)
        self.assertEqual(d_cost, 8.0)
        self.assertEqual(d_path[0], (0, 2))
        self.assertEqual(d_path[-1], (4, 2))
        self.assertNotIn((2, 2), d_path)
        self.assertEqual(a_path[0], (0, 2))
        self.assertEqual(a_path[-1], (4, 2))

        # 2-layer 3D grid with diagonal steps.
        g3 = opt.grid_graph(3, 3, layers=2, diagonal=True, layer_cost=2.0)
        p3, c3 = opt.shortest_path(g3["adjacency"], (0, 0, 0), (2, 2, 1))
        self.assertAlmostEqual(c3, 2.0 * math.sqrt(2.0) + 2.0, places=12)
        self.assertEqual(p3[0], (0, 0, 0))
        self.assertEqual(p3[-1], (2, 2, 1))

    def test_pathfinder_negotiated_congestion_routing(self):
        # 2D crossing nets on a 5x5 grid: greedy shortest paths collide on the middle row/column,
        # and PathFinder resolves overflow to 0 via history + present congestion penalties.
        g = opt.grid_graph(5, 5)
        nets = [
            {"id": "net_h", "source": (0, 2), "target": (4, 2)},
            {"id": "net_v", "source": (2, 1), "target": (2, 3)},
        ]
        res = opt.negotiated_congestion_route(g["adjacency"], nets, max_iterations=25)
        self.assertTrue(res["converged"])
        self.assertEqual(res["final_overflow"], 0)
        self.assertEqual(res["congested_nodes"], {})
        self.assertGreaterEqual(res["iterations"], 2)
        self.assertGreater(res["history"][0]["overflow"], 0)
        # Disjoint intermediate nodes.
        h_nodes = set(res["paths"]["net_h"]) - {(0, 2), (4, 2)}
        v_nodes = set(res["paths"]["net_v"]) - {(2, 1), (2, 3)}
        self.assertEqual(h_nodes & v_nodes, set())

        # Multi-layer 3D routing resolves planar crossings via layer transitions (e.g. PCB 2-layer).
        g2 = opt.grid_graph(5, 5, layers=2, layer_cost=1.5)
        nets_3d = [
            {"id": "n1", "source": (0, 2, 0), "target": (4, 2, 0)},
            {"id": "n2", "source": (2, 0, 0), "target": (2, 4, 0)},
        ]
        res_3d = opt.negotiated_congestion_route(g2["adjacency"], nets_3d, max_iterations=20)
        self.assertTrue(res_3d["converged"])
        self.assertEqual(res_3d["final_overflow"], 0)
        self.assertTrue(any(node[2] == 1 for p in res_3d["paths"].values() for node in p))

        # Multi-terminal net & unsatisfied bottleneck congestion reporting.
        g_line = opt.grid_graph(4, 1)
        unsat = opt.negotiated_congestion_route(
            g_line["adjacency"],
            [{"id": "a", "terminals": [(0, 0), (1, 0), (3, 0)]}, {"id": "b", "source": (0, 0), "target": (3, 0)}],
            max_iterations=4,
            allow_shared_terminals=False,
        )
        self.assertFalse(unsat["converged"])
        self.assertGreater(unsat["final_overflow"], 0)
        self.assertEqual(unsat["iterations"], 4)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            opt.cooling_temperature(1, 1.0, schedule="unknown")
        with self.assertRaises(ValueError):
            opt.cooling_temperature(5, 1.0, steps=4)
        with self.assertRaises(ValueError):
            opt.simulated_annealing(0, lambda x: x, lambda x, r: x, seed=True)
        with self.assertRaises(ValueError):
            opt.simulated_annealing(0, lambda x: float("nan"), lambda x, r: x, steps=1)
        with self.assertRaises(ValueError):
            opt.placement_energy({}, [])
        with self.assertRaises(ValueError):
            opt.placement_energy({"A": (0.0, 0.0)}, [("A", "MISSING")])
        with self.assertRaises(ValueError):
            opt.grid_graph(0, 3)
        with self.assertRaises(ValueError):
            opt.grid_graph(3, 3, blocked=[(1, 1, 0)])
        with self.assertRaises(ValueError):
            opt.negotiated_congestion_route({(0, 0): {(1, 0): 1.0}, (1, 0): {(0, 0): 1.0}}, [])
        with self.assertRaises(ValueError):
            opt.negotiated_congestion_route({(0, 0): {}, (1, 0): {}}, [((0, 0), (1, 0))])

    @unittest.skipUnless(os.getenv("SSIS_STRUCTURE_PROVIDER_ROOT"), "DRAgoWing provider not staged")
    def test_dragowing_visualization_for_annealing_and_routing(self):
        root = Path(os.environ["SSIS_STRUCTURE_PROVIDER_ROOT"]) / "DRAgoWing"
        sa = opt.simulated_annealing(
            10.0,
            lambda x: (x - 2.0) ** 2,
            lambda x, rng: x + rng.uniform(-1.0, 1.0),
            steps=40,
            t_initial=2.0,
            t_final=0.05,
            seed=3,
            record_history=True,
        )
        g = opt.grid_graph(5, 5)
        routed = opt.negotiated_congestion_route(
            g["adjacency"],
            [
                {"id": "net_a", "source": (0, 2), "target": (4, 2)},
                {"id": "net_b", "source": (2, 1), "target": (2, 3)},
            ],
            max_iterations=20,
        )
        self.assertTrue(routed["converged"])

        payload = {
            "series": {
                "x": [row["step"] for row in sa["history"]],
                "y": [row["best_energy"] for row in sa["history"]],
                "title": "焼きなまし収束",
                "x_title": "step",
                "y_title": "best_energy",
            },
            "spatial": {
                "anchors": {
                    "A_src": [0, 2],
                    "A_dst": [4, 2],
                    "B_src": [2, 1],
                    "B_dst": [2, 3],
                },
                "elements": [
                    {"type": "polyline", "points": [list(p) for p in routed["paths"]["net_a"]], "name": "net_a"},
                    {"type": "polyline", "points": [list(p) for p in routed["paths"]["net_b"]], "name": "net_b"},
                ],
                "title": "PathFinder配線",
            },
        }

        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                """
import json, sys
from xml.etree import ElementTree
sys.path.insert(0, sys.argv[1])
import dragowing
payload = json.load(sys.stdin)
for ctor, args in ((dragowing.series_figure, payload["series"]), (dragowing.spatial_figure, payload["spatial"])):
    svg = ElementTree.fromstring(dragowing.figure_svg(ctor(**args)))
    assert svg.tag.endswith("svg")
""",
                str(root.resolve()),
            ],
            input=json.dumps(payload, allow_nan=False),
            text=True,
            check=True,
            timeout=30,
        )


if __name__ == "__main__":
    unittest.main()
