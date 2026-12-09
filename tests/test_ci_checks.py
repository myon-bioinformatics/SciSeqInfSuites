"""Verify CI dispatch and file receipts use the locked canonical execution provider."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import ci_checks as checks


SHA = "a" * 40


def result(*, stdout="", returncode=0, timed_out=False):
    return SimpleNamespace(stdout=stdout, returncode=returncode, timed_out=timed_out)


class BrowserDispatchTests(unittest.TestCase):
    def test_structure_capture_uses_canonical_server_and_preserves_failure(self):
        import hashlib
        import json
        from unittest.mock import Mock
        from examples import structure_browser

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "assets").mkdir()
            bundle = b"export default {};"
            originals = {
                "benchmark.json": b'{"source_sha256":"fixture"}',
                "structure.html": b"<html><head></head><body></body></html>",
                "figure.json": b'{"data":[]}',
                "preview-figure.json": b'{"data":[]}',
                "assets/plotly.min.mjs": bundle,
                "assets/plotly.build.json": json.dumps({
                    "schema": "makimono-plotly-build/1",
                    "bundle": {"sha256": hashlib.sha256(bundle).hexdigest(), "bytes": len(bundle)},
                    "exports": ["renderFigure"],
                }).encode(),
            }
            for name, data in originals.items():
                (root / name).write_bytes(data)
            # Only the provider boundary is replaced: a stale import is not available.
            btk = SimpleNamespace(
                find_browser=Mock(),
                serve_static=Mock(side_effect=OSError("bind failed")),
                write_capture_evidence_cli=Mock(return_value=0),
            )
            playwright = SimpleNamespace(sync_playwright=Mock())
            with patch.dict(sys.modules, {"btk": btk, "playwright.sync_api": playwright,
                                          "btklib.evidence_gif": None}), \
                    patch.dict(os.environ, {"GITHUB_SHA": SHA, "GITHUB_RUN_ID": "123",
                                            "GITHUB_RUN_ATTEMPT": "1"}), \
                    patch("builtins.print"):
                with self.assertRaisesRegex(OSError, "bind failed"):
                    structure_browser.capture(root)
            btk.serve_static.assert_called_once_with(root)
            playwright.sync_playwright.assert_not_called()
            btk.find_browser.assert_not_called()
            btk.write_capture_evidence_cli.assert_called_once()
            self.assertEqual(btk.write_capture_evidence_cli.call_args.args[0][-2:], ["--stage", "failed"])
            receipt = json.loads((root / "browser/browser.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["capture_status"], "failed")
            self.assertNotEqual(receipt["stage"], "complete")
            self.assertEqual(receipt["error"], "OSError: bind failed")
            self.assertEqual(receipt["sha"], SHA)
            self.assertTrue(all((root / name).read_bytes() == data for name, data in originals.items()))

    def test_browser_records_the_observed_checkout(self):
        with patch.object(checks._cli, "run_command", side_effect=[result(stdout="b" * 40), result()]) as run, \
                patch("builtins.print") as shown:
            self.assertEqual(checks.cmd_run_structure_browser("reports/9eww"), 0)
        command = run.call_args_list[0].args[0]
        self.assertEqual(command.argv[:2], ("git", "-C"))
        self.assertEqual(command.argv[-2:], ("rev-parse", "HEAD"))
        self.assertEqual(run.call_args_list[0].kwargs["timeout"], 10)
        self.assertTrue(run.call_args_list[0].kwargs["check"])
        self.assertEqual(run.call_args_list[0].kwargs["max_output_bytes"], 4096)
        shown.assert_called_once_with("BrowserTestKit " + "b" * 40)

    def test_browser_dispatch_preserves_argv_env_and_status(self):
        with tempfile.TemporaryDirectory(prefix="ssis 日本語 ") as directory:
            root = Path(directory)
            btk = root / ".test-deps" / "BrowserTestKit"
            with patch.object(checks, "ROOT", root), patch.dict(os.environ, {"PYTHONPATH": "old"}):
                with patch.object(checks._cli, "run_command", side_effect=[
                    result(stdout=SHA + "\n"), result(returncode=7),
                ]) as run:
                    self.assertEqual(checks.cmd_run_structure_browser("reports/with space"), 7)
            self.assertEqual(run.call_count, 2)
            call = run.call_args_list[1]
            self.assertEqual(call.args[0].argv, (
                "uv", "run", "--project", str(btk), "--locked", "--no-dev",
                "--group", "browser", "--python", sys.executable,
                "python", "examples/structure_browser.py", "reports/with space",
            ))
            self.assertEqual(call.kwargs["cwd"], root)
            self.assertEqual(call.kwargs["env"]["PYTHONPATH"], os.pathsep.join([
                str(root), str(btk),
            ]))
            self.assertFalse(call.kwargs["capture"])
            self.assertEqual(call.kwargs["timeout"], 210)

    def test_timeout_and_incomplete_exit_are_nonzero(self):
        for candidate, expected in (
            (result(returncode=None, timed_out=True), 124),
            (result(returncode=None), 1),
            (result(returncode=0), 0),
        ):
            with self.subTest(candidate=candidate), patch.object(checks._cli, "run_command", side_effect=[
                result(stdout=SHA), candidate,
            ]):
                self.assertEqual(checks.cmd_run_structure_browser("out"), expected)



class UnittestReceiptTests(unittest.TestCase):
    def test_actual_child_report_and_nonempty_guard(self):
        import io

        # A real, isolated stdlib suite exercises the new pinned provider;
        # never recursively start this repository's whole test suite.
        for source, expected, marker in (
            ("import unittest\nclass T(unittest.TestCase):\n"
             "    def test_ok(self): self.assertTrue(True)\n", 0, b"Ran 1 test"),
            ("import unittest\nclass T(unittest.TestCase):\n"
             "    def test_bad(self): self.fail('intentional failure')\n", 1, b"intentional failure"),
            ("# no tests\n", (1, 5), b"Ran 0 tests"),
        ):
            with self.subTest(expected=expected, marker=marker), tempfile.TemporaryDirectory(prefix="ssis receipt ") as directory:
                root = Path(directory)
                (root / "tests").mkdir()
                (root / "tests" / "test_probe.py").write_text(source, encoding="utf-8")
                log = root / "report" / "unittest.log"
                capture = SimpleNamespace(buffer=io.BytesIO())
                with patch.object(checks, "ROOT", root), patch.object(checks.sys, "stdout", capture):
                    status = checks.cmd_unittest(log)
                    if isinstance(expected, tuple):
                        # Native unittest may return 0 for an empty discovery;
                        # the guard rejects that, while native nonzero is preserved.
                        self.assertIn(status, expected)
                    else:
                        self.assertEqual(status, expected)
                self.assertEqual(capture.buffer.getvalue(), log.read_bytes())
                self.assertIn(marker, log.read_bytes())

    def test_timeout_missing_exit_and_empty_suite_preserve_receipt(self):
        import io

        for candidate, expected, receipt in (
            (result(returncode=None, timed_out=True), 124, b"Ran 1 test in 0.01s\n"),
            (result(returncode=None), 1, b"Ran 1 test in 0.01s\n"),
            (result(returncode=0), 1, b"Ran 0 tests in 0.01s\n"),
            (result(returncode=5), 5, b"Ran 0 tests in 0.01s\n"),
            (result(returncode=7), 7, b"Ran 1 test in 0.01s\nFAILED\n"),
        ):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                log = Path(directory) / "unittest.log"

                def partial(command, **kwargs):
                    self.assertEqual(command.argv, (
                        sys.executable, "-S", "-m", "unittest", "discover", "-s", "tests", "-v",
                    ))
                    self.assertEqual(kwargs["cwd"], checks.ROOT)
                    self.assertFalse(kwargs["capture"])
                    self.assertTrue(kwargs["merge_stderr"])
                    self.assertEqual(kwargs["timeout"], 600)
                    kwargs["stdout_file"].write(receipt)
                    return candidate

                capture = SimpleNamespace(buffer=io.BytesIO())
                with patch.object(checks._cli, "run_command", side_effect=partial):
                    with patch.object(checks.sys, "stdout", capture):
                        self.assertEqual(checks.cmd_unittest(log), expected)
                self.assertEqual(capture.buffer.getvalue(), log.read_bytes())

    def test_ranking_file_uses_stdout_only(self):
        import io
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "provenance.json").write_text("{}", encoding="utf-8")
            results = root / "results"
            row = {"metrics": {}, "threshold_counts": {}}
            payload = json.dumps({**row, "reference": row}).encode()

            def fake(command, **kwargs):
                if "stdout_file" in kwargs:
                    self.assertFalse(kwargs["capture"])
                    self.assertFalse(kwargs.get("merge_stderr", False))
                    self.assertTrue(kwargs["check"])
                    self.assertEqual(kwargs["timeout"], 600)
                    kwargs["stdout_file"].write(payload)
                return result()

            with patch.object(checks, "ROOT", root), patch.object(checks._cli, "run_command", side_effect=fake) as run:
                with patch.object(checks.sys, "stdout", io.StringIO()):
                    self.assertEqual(checks.cmd_search_review(root / "TalkCompress", model_dir, results), 0)
            self.assertEqual(run.call_count, 3)
            fetch = run.call_args_list[0]
            self.assertEqual(fetch.args[0].argv, (
                sys.executable, "-m", "talklib.ai_readability", "fetch",
                "minilm-l6-xnli-onnx", "--dest", str(model_dir.resolve()),
            ))
            self.assertEqual(fetch.kwargs["cwd"], (root / "TalkCompress").resolve())
            self.assertTrue(fetch.kwargs["check"])
            self.assertEqual((results / "ranking.json").read_bytes(), payload)
            self.assertEqual((results / "provenance.json").read_bytes(), b"{}")


if __name__ == "__main__":
    unittest.main()
