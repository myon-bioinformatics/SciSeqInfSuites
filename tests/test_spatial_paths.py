"""Numeric path contracts independent of HTML, SVG, Plotly, or an installed backend."""
import json
import math
import unittest
from itertools import product

from ssislib.spatial_paths import spatial_paths


class SpatialPathsTests(unittest.TestCase):
    def test_named_anchors_line_polygon_and_offsets(self):
        anchors = {"始点": [0, 0], "A": [4, 0], "B": [4, 3]}
        elements = [
            {"type": "line", "points": ["始点", "A"]},
            {"type": "polyline", "points": ["A", {"anchor": "A", "offset": [-1, 1]}, "B"],
             "closed": True},
            {"type": "polygon", "points": ["始点", "A", "B", "始点"]},
        ]
        result = spatial_paths(anchors, elements)
        self.assertEqual(result["anchors"], {"始点": (0., 0.), "A": (4., 0.), "B": (4., 3.)})
        self.assertEqual(result["paths"], [
            [(0., 0.), (4., 0.)],
            [(4., 0.), (3., 1.), (4., 3.), (4., 0.)],
            [(0., 0.), (4., 0.), (4., 3.), (0., 0.)],
        ])
        self.assertEqual(anchors["A"], [4, 0])
        self.assertEqual(len(elements[2]["points"]), 4)
        self.assertEqual(list(result["anchors"]), ["始点", "A", "B"])
        self.assertTrue(json.dumps(result, allow_nan=False))

    def test_bezier_2d_3d_analytic_reference(self):
        ctrl = [(0, 1, 2), (2, 5, 1), (8, 3, -1)]
        for dims, steps in product((2, 3), (2, 16, 256)):
            with self.subTest(dims=dims, steps=steps):
                points = [p[:dims] for p in ctrl]
                path = spatial_paths(elements=[{"type": "bezier", "points": points, "steps": steps}],
                                     dims=dims)["paths"][0]
                self.assertEqual(len(path), steps + 1)
                self.assertEqual(path[0], points[0])
                self.assertEqual(path[-1], points[-1])
                for i, actual in enumerate(path):
                    t = i / steps
                    expected = [(1-t)**2 * a + 2*t*(1-t)*b + t*t*c
                                for a, b, c in zip(*points)]
                    for x, y in zip(actual, expected, strict=True):
                        self.assertAlmostEqual(x, y)
                closed = spatial_paths(elements=[{"type": "bezier", "points": points, "steps": steps,
                                                     "closed": True}], dims=dims)["paths"][0]
                self.assertEqual(closed, path + [path[0]])

    def test_circles_and_ellipses_preserve_analytic_locus_and_closure(self):
        for (kind, rx, ry), steps in product((("circle", 2, 2), ("ellipse", 3, 1)), (8, 48, 256)):
            with self.subTest(kind=kind, steps=steps):
                path = spatial_paths({"C": [4, -2]}, [
                    {"type": kind, "center": "C", "rx": rx, "ry": ry, "steps": steps},
                ])["paths"][0]
                self.assertEqual(len(path), steps + 1)
                self.assertEqual(path[0], (4 + rx, -2))
                self.assertEqual(path[-1], path[0])
                for x, y in path:
                    self.assertAlmostEqual(((x - 4) / rx)**2 + ((y + 2) / ry)**2, 1.)
        self.assertEqual(spatial_paths(elements=[{"type": "circle", "center": [0, 0], "rx": 1}])
                         ["paths"][0][0], (1., 0.))

    def test_invalid_geometries_and_nonfinite_results(self):
        cyclic = {"anchor": "A"}
        cyclic["anchor"] = cyclic
        for kind, minimum, geometry in (
            ("bezier", 2, dict(points=["A", [1, 1]])),
            ("circle", 8, dict(center="A", rx=1)),
            ("ellipse", 8, dict(center="A", rx=1, ry=2)),
        ):
            for steps in (minimum - 1, 257, float(minimum), True):
                with self.subTest(kind=kind, steps=steps), self.assertRaisesRegex(ValueError, "steps"):
                    spatial_paths({"A": [0, 0]}, [dict(geometry, type=kind, steps=steps)])
        invalid = [
            {"type": "line", "points": ["A"]},
            {"type": "line", "points": ["A", "missing"]},
            {"type": "line", "points": ["A", [True, 1]]},
            {"type": "line", "points": ["A", [math.inf, 1]]},
            {"type": "line", "points": ["A", [2**53, 1]]},
            {"type": "line", "points": ["A", [1, 2]], "closed": 1},
            {"type": "line", "points": ["A", cyclic]},
            {"type": "line", "points": ["A", {"anchor": [1e308, 0], "offset": [1e308, 0]}]},
            {"type": "polygon", "points": ["A", [1, 0]]},
            {"type": "bezier", "points": ["A"] * 17},
            {"type": "ellipse", "center": "A", "rx": 0},
            {"type": "ellipse", "center": [1e308, 0], "rx": 1e308},
            {"type": "circle", "center": "A", "rx": 1, "color": "red"},
            {"type": "line", "points": ["A", [1, 0]], 2: "unexpected"},
            {"type": "unknown"},
        ]
        for i, element in enumerate(invalid):
            with self.subTest(case=i), self.assertRaises(ValueError):
                spatial_paths({"A": [0, 0]}, [element])
        with self.assertRaises(ValueError):
            spatial_paths()
        with self.assertRaises(ValueError):
            spatial_paths({"A": [0, math.nan]})
        with self.assertRaises(ValueError):
            spatial_paths({"A": [0, 0, 0]}, [{"type": "circle", "center": "A", "rx": 1}], dims=3)
        with self.assertRaises(ValueError):
            spatial_paths({"A": [0, 0]}, dims=2.0)


if __name__ == "__main__":
    unittest.main()
