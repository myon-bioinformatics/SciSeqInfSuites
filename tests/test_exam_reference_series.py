"""One ordered SSIS sweep feeds both DRAgoWing renderers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from ssislib import exam_science_catalog as catalog


MODEL = "fabry_perot_etalon"
OUTPUTS = ("transmission", "reflectance")


def etalon_series():
    return catalog.exam_reference_series(
        MODEL, points=((nm, {"cavity_spacing_m": 1e-3 + nm * 1e-9}) for nm in range(-125, 126)),
        outputs=OUTPUTS, reflectivity=0.2,
    )


class ReferenceSeriesTests(unittest.TestCase):
    def test_one_call_per_point_for_both_traces(self):
        with patch.object(catalog, "solve_exam_reference", wraps=catalog.solve_exam_reference) as solve:
            traces = etalon_series()
            self.assertEqual(solve.call_count, 251)
        self.assertEqual([t["name"] for t in traces], list(OUTPUTS))
        for trace in traces:
            self.assertEqual(trace["x"], list(range(-125, 126)))
            self.assertEqual(len(trace["y"]), 251)
        for nm, t, r in zip(traces[0]["x"], traces[0]["y"], traces[1]["y"], strict=True):
            expected = catalog.fabry_perot_etalon(cavity_spacing_m=1e-3 + nm * 1e-9, reflectivity=0.2)
            self.assertEqual((t, r), (expected["transmission"], expected["reflectance"]))
            self.assertAlmostEqual(t + r, 1.0)

    def test_discrete_axis_keeps_order_and_repeated_coordinates(self):
        points = [(turn, {"angle_deg": angle}) for turn, angle in [(3, 30), (1, 60), (3, 45)]]
        key = "period_s"
        trace, = catalog.exam_reference_series("conical_pendulum", points=points, outputs=[key])
        self.assertEqual(trace["x"], [3, 1, 3])
        self.assertEqual(trace["y"], [catalog.conical_pendulum(**params)[key] for _, params in points])

    def test_reject_incomplete_or_invalid_observations(self):
        valid = [(0, {}), (1, {})]
        for outputs in ([], "transmission", [" "], ["transmission"] * 2, ["missing"]):
            with self.subTest(outputs=outputs), self.assertRaises(ValueError):
                catalog.exam_reference_series(MODEL, points=valid, outputs=outputs)
        for points in ([], valid[:1], [(True, {}), (1, {})], [(float("nan"), {}), (1, {})],
                       [(1, None)], [(1, {"reflectivity": 0.5}), (2, {})]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                catalog.exam_reference_series(MODEL, points=points, outputs=OUTPUTS, reflectivity=0.2)
        with self.assertRaisesRegex(ValueError, "point 1 has no output finesse_exact"):
            catalog.exam_reference_series(MODEL, outputs=["finesse_exact"],
                                          points=[(0, {"reflectivity": 0.2}), (1, {"reflectivity": 0.1})])
        with patch.object(catalog, "solve_exam_reference", return_value={"bad": float("inf")}):
            with self.assertRaises(ValueError):
                catalog.exam_reference_series(MODEL, points=valid, outputs=["bad"])

    @unittest.skipUnless(os.getenv("SSIS_STRUCTURE_PROVIDER_ROOT"), "DRAgoWing provider not staged")
    def test_real_svg_and_gif_from_one_spec(self):
        root = Path(os.environ["SSIS_STRUCTURE_PROVIDER_ROOT"]) / "DRAgoWing"
        # Isolate provider imports from other staged integration tests.
        subprocess.run([sys.executable, "-I", "-S", "-c", """
import json, sys
from xml.etree import ElementTree
sys.path.insert(0, sys.argv[1])
import dragowing
series = json.load(sys.stdin)
spec = dragowing.gif_series_figure(series, x_title="offset (nm)", y_title="fraction", frames=24)
assert spec["layout"]["xaxis"]["title"]["text"] == "offset (nm)"
assert [{k: t[k] for k in ("name", "x", "y")} for t in spec["data"]] == series
svg = ElementTree.fromstring(dragowing.figure_svg(spec))
assert svg.tag.endswith("svg") and "offset (nm)" in "".join(svg.itertext())
gif = dragowing.figure_gif(spec)
assert gif.startswith(b"GIF89a") and gif.endswith(b";")
assert gif.count(bytes.fromhex("21 f9 04")) == 24
""", str(root.resolve())], input=json.dumps(etalon_series(), allow_nan=False),
                       text=True, check=True, timeout=30)
