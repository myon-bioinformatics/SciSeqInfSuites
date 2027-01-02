"""Regression contracts for SSIS evidence, not machine-dependent speed thresholds."""
import io, json, unittest
from hashlib import sha256
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout; from pathlib import Path; from types import SimpleNamespace; from unittest.mock import patch

from tools import benchmark_evaluation as evaluation
from scripts import benchmark_iupac_masks as iupac
from ssislib import load_vendored


class BenchmarkEvaluationTests(unittest.TestCase):
    def test_environment_records_fresh_provider_source_without_repeat_observation(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "yourself.py"
            with (patch.object(evaluation._yourself, "__file__", str(source)),
                  patch.object(evaluation._yourself, "collect", return_value={"schema_version": 1}) as facts,
                  patch.object(evaluation._yourself, "resource_facts", return_value={"memory_available_bytes": None}) as resources):
                for payload in (b"original", b"changed"):
                    source.write_bytes(payload)
                    result = evaluation.environment()
                    self.assertEqual(result["provider_source"],
                                     {"sha256": sha256(payload).hexdigest(), "status": "observed"})
                    self.assertIsNone(result["resources"]["memory_available_bytes"])
                source.unlink()
                missing = evaluation.environment()
                self.assertEqual(missing["provider_source"],
                                 {"sha256": None, "status": "FileNotFoundError"})
                with patch.object(Path, "open", side_effect=PermissionError("private path")):
                    denied = evaluation.environment()
                self.assertEqual(denied["provider_source"],
                                 {"sha256": None, "status": "PermissionError"})
                self.assertEqual(facts.call_count, 4)
                self.assertEqual(resources.call_count, 4)
                self.assertNotIn(directory, json.dumps(denied))

    def test_historical_iupac_real_observations(self):
        path = Path(__file__).resolve().parents[1] / "docs/iupac-mask-measurement.toon"
        codec = load_vendored("ssis_json_structure", "vendor/json_structure.py")
        source = codec.parse_toon(path.read_text(encoding="utf-8"))
        result = iupac.replay_iupac(source)
        self.assertEqual(result["source_metadata"]["python"], "3.12.14")
        expected = {"whole": (-15939901, -16629191, -13851706, -6910419, 136666867),
                    "chunks_1024": (-14114842, -18430944, -13516811, -5502971, 146176622)}
        for row in result["measurements"]:
            middle, q25, q75, q95, gain = expected[row["case"]]
            report = row["comparison"]
            paired = report["paired"]
            self.assertTrue(row["output_equal"])
            self.assertEqual(paired["matched_pairs"], 9)
            self.assertEqual(paired["difference"]["median"], middle)
            self.assertEqual(paired["difference"]["nearest_rank_percentiles"],
                             {"25": q25, "50": middle, "75": q75, "95": q95, "99": q95})
            self.assertEqual(paired["difference_mass"], {"negative": gain, "positive": 0})
            self.assertEqual(paired["directions"]["less"]["numerator"], 9)
            self.assertEqual(report["magnitude_balance"]["score"], 1)
            self.assertEqual(report["by_baseline_precedes_candidate"]["unknown_condition"], 9)
            plan = report["by_planned_baseline_precedes_candidate"]
            self.assertEqual(plan["given_true"]["numerator"], 5)
            self.assertEqual(plan["given_false"]["numerator"], 4)
            self.assertEqual(row["order_evidence"], "documented_plan_only")
        self.assertEqual(codec.parse_toon(path.read_text(encoding="utf-8")), source)

    def test_missing_ties_and_large_adverse_tail_are_not_hidden(self):
        rows = [
            {"id": "a", "order": ["old", "new"], "ns": {"old": 10, "new": 9}},
            {"id": "b", "order": ["new", "old"], "ns": {"old": 10, "new": 9}},
            {"id": "c", "order": ["old", "new"], "ns": {"old": 10, "new": 30}},
            {"id": "d", "order": ["old", "new"], "ns": {"old": 10, "new": None}},
            {"id": "e", "order": None, "ns": {"old": 10, "new": 10}},
            {"id": "f", "order": None, "ns": {"old": None, "new": None}},
        ]
        report = evaluation.summarize_comparison(rows, "old", "new")
        paired = report["paired"]
        self.assertEqual(paired["total_pairs"], 6)
        self.assertEqual(paired["matched_pairs"], 4)
        self.assertEqual(paired["missing"], {"baseline": [], "candidate": ["d"], "both": ["f"]})
        self.assertEqual(paired["difference_mass"], {"negative": 2, "positive": 20})
        self.assertEqual(paired["directions"]["less"]["numerator"], 2)
        self.assertEqual(paired["directions"]["equal"]["numerator"], 1)
        self.assertEqual(paired["directions"]["greater"]["numerator"], 1)
        self.assertEqual(paired["difference"]["nearest_rank_percentiles"]["95"], 20)
        self.assertAlmostEqual(report["magnitude_balance"]["score"], 1/101)
        self.assertEqual(report["magnitude_balance"]["kind"], "descriptive_not_probability")
        conditional = report["by_baseline_precedes_candidate"]
        self.assertEqual(conditional["given_true"]["rate"], 0.5)
        self.assertEqual(conditional["given_true"]["bounds"], {"lower": 1/3, "upper": 2/3})
        self.assertEqual(conditional["unknown_condition"], 2)

    def test_empty_all_missing_and_tied_are_distinct(self):
        for rows, expected_count in (([], 0), ([{"id": "a", "ns": {}}], 1),
                                     ([{"id": "a", "ns": {"old": 1, "new": 1}}], 1)):
            report = evaluation.summarize_comparison(rows, "old", "new")
            self.assertEqual(report["paired"]["total_pairs"], expected_count)
            self.assertIsNone(report["magnitude_balance"]["score"])
        self.assertIsNone(evaluation.summarize_comparison([], "old", "new")["paired"]["difference"])

    def test_bad_evidence_is_rejected_not_truncated(self):
        row = {"id": "a", "order": ["old", "new"], "ns": {"old": 1, "new": 0}}
        with self.assertRaises(ValueError):
            evaluation.summarize_comparison([row, row], "old", "new")
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                evaluation.summarize_comparison([{"id": "a", "ns": {"old": bad}}],
                                                 "old", "new")
        with self.assertRaises(ValueError):
            iupac.replay_iupac({"repeats": 2, "measurements": [
                {"case": "whole", "before_ns": [1], "after_ns": [1, 2]}]})

    def test_live_iupac_checks_each_measured_result(self):
        old_anchor = SimpleNamespace(find_matches=lambda *a, **kw: [1])
        old_stream = SimpleNamespace(match_chunks=lambda *a, **kw: [])
        out = io.StringIO()
        with (patch.object(iupac, "reference", side_effect=[old_anchor, old_stream]),
              patch.object(iupac, "environment", return_value={"test": True}),
              patch.object(iupac.anchor_matcher, "find_matches", side_effect=[[1], [2]]),
              patch.object(iupac._probe, "timed_call", side_effect=lambda call: (call(), 7)),
              redirect_stdout(out)):
            with self.assertRaisesRegex(SystemExit, "output mismatch: whole sample 1"):
                iupac.main()
        self.assertEqual(out.getvalue(), "")
