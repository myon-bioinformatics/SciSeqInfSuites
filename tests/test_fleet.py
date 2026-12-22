"""Fleet contracts through the parent's shared checks (vendor/fleet_check.py): vendor lock and
xprobe provenance, parent pins, action pins, CI Python setup, benchmark guard; stdlib unittest, also under pytest.

Helper behavior tests belong to upstream xprobe; this repository checks provenance and consumer integration.
"""
import json
import re
import sys
from pathlib import Path
import unittest


from ssislib import load_vendored


fleet = load_vendored("ssis_fleet_check", "vendor/fleet_check.py")

ROOT = fleet.repo_root(__file__)
PARENT_WORKFLOW_PIN = "main"  # 🔁 own sources follow main (2026-11-28)
PARENT_PAGES_PIN = "main"  # 🔁 own sources follow main (2026-11-28)


class FleetTests(unittest.TestCase):
    def test_vendor_lock_matches_checked_in_bytes_accepted_commits_and_sources(self):
        # check_lock verifies ref == commit, the placed bytes against blob_sha / sha256, and each row's origin.
        rows = fleet.check_lock(ROOT, sources={
            "vendor/xprobe.py": ("myon-bioinformatics/xprobe", "xprobe.py"),
            "vendor/xprobe_pytest.py": ("myon-bioinformatics/xprobe", "scripts/xprobe_pytest.py"),
            "vendor/xprobe-LICENSE": ("myon-bioinformatics/xprobe", "LICENSE"),
            "vendor/fleet_check.py": (fleet.PARENT, "tools/fleet_check.py"),
            "AGENTS.md": (fleet.PARENT, "templates/agents/SciSeqInfSuites.md"),
            "vendor/myon-bioinformatics-LICENSE": (fleet.PARENT, "LICENSE"),
            "vendor/cli_args.py": ("myon-bioinformatics/cli_args", "cli_args.py"),
            "vendor/cli_args-LICENSE": ("myon-bioinformatics/cli_args", "LICENSE"),
            "vendor/ffss_rk4.py": ("myon-bioinformatics/FluidFullSpeedSimulation", "fluidlib/rk4.py"),
            "vendor/ffss-LICENSE": ("myon-bioinformatics/FluidFullSpeedSimulation", "LICENSE"),
            "vendor/saka_metrics.py": ("myon-bioinformatics/SakAnalytics", "sakalib/metrics.py"),
            "vendor/sakanalytics-LICENSE": ("myon-bioinformatics/SakAnalytics", "LICENSE"),
            "vendor/yourself.py": ("myon-bioinformatics/yourself", "yourself.py"),
            "vendor/yourself-LICENSE": ("myon-bioinformatics/yourself", "LICENSE"),
            "vendor/pyth_conditions.py": ("myon-bioinformatics/PythDRagoras", "pythlib/conditions.py"),
            "vendor/pythdragoras.py": ("myon-bioinformatics/PythDRagoras", "pythdragoras.py"),
            "vendor/pythdragoras-LICENSE": ("myon-bioinformatics/PythDRagoras", "LICENSE"),
            "vendor/xml_structure.py": ("myon-bioinformatics/Ironmate", "ironlib/xml_structure.py"),
            "vendor/ironmate-LICENSE": ("myon-bioinformatics/Ironmate", "LICENSE"),
        })
        for name in ("vendor/xprobe.py", "vendor/xprobe_pytest.py", "vendor/xprobe-LICENSE"):
            self.assertEqual(rows[name]["ref"], "main")  # 🔁 own sources follow main
            self.assertEqual(rows[name]["commit"], rows["vendor/xprobe.py"]["commit"])

    def test_pinned_runtime_helper(self):
        xprobe = load_vendored("ssis_xprobe", "vendor/xprobe.py")
        self.assertTrue(callable(xprobe.pytest_receipt))

    def test_vendor_loading_uses_the_locked_cli_provider(self):
        provider = load_vendored("ssis_cli_args", "vendor/cli_args.py")
        self.assertIs(provider.load_vendored("ssis_fleet_check",
                                            ROOT / "vendor/fleet_check.py"), fleet)
        with self.assertRaises(ImportError):
            load_vendored("ssis_fleet_check", "vendor/xprobe.py")

    def test_parent_workflow_references_use_reviewed_rollout_commit(self):
        pages = fleet.PARENT + "/.github/workflows/reusable-pages-static.yml"
        self.assertIn((pages, PARENT_PAGES_PIN, None), fleet.check_actions(ROOT, workflow="pages.yml"))
        pins = fleet.parent_refs(ROOT)
        pins.remove(PARENT_PAGES_PIN)
        self.assertEqual(set(pins), {PARENT_WORKFLOW_PIN})

    def test_every_action_is_pinned_by_full_sha_with_version_comment(self):
        fleet.check_actions(ROOT)

    def test_setup_precedes_first_plain_python_command(self):
        fleet.workflow_job(ROOT, "test", setup="astral-sh/setup-uv@",
                           inputs=('python-version: "${{ matrix.python-version }}"', "activate-environment: true"))

    def test_benchmark_mismatch_exits_under_optimization_without_reporting_success(self):
        patch = "g['reference'] = lambda *args: types.SimpleNamespace(find_matches=lambda *a, **kw: {})"
        result = fleet.run_main(ROOT, "scripts/benchmark_iupac_masks.py", patch, optimized=True, timeout=30)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("output mismatch", result.stderr)
        self.assertEqual(result.stdout, "")




class UnifiedCIProducerTests(unittest.TestCase):
    def test_legacy_lanes_are_replaced_by_one_matrix(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertNotIn("\n  portability:", workflow)
        self.assertNotIn("\n  portability-identity:", workflow)
        self.assertNotIn("PYTHONPATH: build/shared", workflow)
        self.assertNotIn("uv sync --locked", workflow)
        self.assertIn('testpaths = ["tests"]', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        runtime = fleet.workflow_job(ROOT, "runtime", "ci.yml")
        self.assertIn("reusable-stdlib-runtime.yml@main", runtime)
        self.assertIn('python-versions: \'["3.14"]\'', runtime)  # ubuntu 3.12 is the test lane's -S unittest
        self.assertIn('"os":"windows-latest","python":"3.12"', runtime)
        self.assertIn('"os":"macos-latest","python":"3.12"', runtime)
        self.assertNotIn("3.15", runtime)
        job = fleet.workflow_job(ROOT, "test", "ci.yml")
        self.assertIn("runs-on: ${{ matrix.os }}", job)
        self.assertIn("python -S -m unittest discover -s tests -p test_sequence_readers.py -v", job)
        self.assertIn("python -S scripts/ci_checks.py tracked-bytecode", job)
        self.assertIn("python -S scripts/ci_checks.py unittest --log", job)
        self.assertIn("enforce-rfp: true", fleet.workflow_job(ROOT, "actionlint", "ci.yml"))
        self.assertIn("uv run --locked pytest ${{ matrix.tests || 'tests' }} -p vendor.xprobe_pytest", job)
        self.assertIn("name: junit-${{ matrix.artifact }}", job)
        self.assertIn("path: reports/${{ matrix.report }}", job)
        self.assertIn("if-no-files-found: error", job)
        # Check provider identities and their own guards, not a count of all
        # matching conditional steps (unrelated steps may share that guard).
        expected_providers = {
            "PythDRagoras", "DRAgoWing", "FluidFullSpeedSimulation", "ascii_artist",
            "PySaiyanWeBoo", "TalkCompress", "CaChereCyCle", "ONTO", "Ironmate",
        }
        staged = []
        producer = job.index("name: Record native pytest outcomes and JUnit")
        for step in job.split("\n      - name: ")[1:]:
            paths = re.findall(r"(?m)^          path: \.test-deps/structure/([^/\s]+)$", step)
            if not paths:
                continue
            self.assertEqual(len(paths), 1)
            provider = paths[0]
            staged.append(provider)
            self.assertIn("if: matrix.os == 'ubuntu-latest' && matrix.python-version == '3.15'", step)
            self.assertIn(f"repository: myon-bioinformatics/{provider}", step)
            self.assertLess(job.index("name: " + step.splitlines()[0]), producer)
        self.assertCountEqual(staged, expected_providers)
        self.assertIn("fluidlib/spring_launch_verlet.py", job)
        self.assertIn("onto.py", job)
        self.assertIn("ironlib/phylo_xml.py", job)
        self.assertNotIn("ontolib/typed_graph.py", job)

    def test_native_junit_is_preserved_beside_independent_stdlib_gate(self):
        # 🧵 pytest and stdlib share one native parallel group; receipts survive
        # failure of either member. Keep one native candidate cross-check at the Python
        # floor; Aoi C004 exercises the pinned provider grid on both Python versions.
        job = fleet.workflow_job(ROOT, "test", "ci.yml")
        self.assertEqual(job.count("      - parallel:\n"), 1)
        group = job.index("      - parallel:\n")
        receipt = job.index("\n      - name: Preserve raw JUnit\n")
        observations = job.index("\n      - name: Preserve native observations\n")
        self.assertLess(group, observations)
        self.assertLess(observations, receipt)
        members = job[group:observations]
        self.assertIn("          - name: Record native pytest outcomes and JUnit\n            env:\n", members)
        self.assertIn("          - name: Run unit tests without site-packages\n"
                      "            if: matrix.os == 'ubuntu-latest' && matrix.exam != 'true'\n", members)
        self.assertIn("          - name: Exercise runtime behavior without site-packages\n"
                      "            if: matrix.os != 'ubuntu-latest'\n", members)
        self.assertEqual(members.count("          - name: "), 3)
        native = members.split("- name: Record native pytest outcomes and JUnit", 1)[1].split("          - name: ", 1)[0]
        self.assertIn("SSIS_EXAM_PROVIDER_ROOT: ${{ matrix.exam == 'true' && "
                      "format('{0}/.test-deps/exam/FluidFullSpeedSimulation', github.workspace) || '' }}", native)
        stdlib = members.split("- name: Run unit tests without site-packages", 1)[1].split("          - name: ", 1)[0]
        self.assertNotIn("SSIS_EXAM_PROVIDER_ROOT:", stdlib)
        self.assertIn('--log "${RUNNER_TEMP}/unittest.log"', members)
        self.assertNotIn("reports/", members.split("- name: Run unit tests without site-packages")[1])
        # Ensure future pin bumps still stage both the shared engine and all
        # wave modules before the native candidate test; reject a suite-only sparse list.
        exam_step = job.split("- name: Stage pinned FFSS exam simulation provider", 1)[1].split("\n      - name:", 1)[0]
        self.assertIn("if: matrix.exam == 'true'", exam_step)
        self.assertRegex(job, r"(?m)^      SSIS_EXAM_PROVIDER_SHA: [0-9a-f]{40}(?: |$)")
        self.assertIn("ref: ${{ env.SSIS_EXAM_PROVIDER_SHA }}", exam_step)
        self.assertIn("path: .test-deps/exam/FluidFullSpeedSimulation", exam_step)
        self.assertIn("sparse-checkout-cone-mode: false", exam_step)
        self.assertIn("fluidlib/generalized_exam_*.py", exam_step)
        self.assertNotIn("fluidlib/generalized_exam_suite.py", exam_step)
        self.assertLess(job.index("- name: Stage pinned FFSS exam simulation provider"), group)
        for name in ("Preserve native observations", "Preserve raw JUnit"):
            self.assertIn(f"      - name: {name}\n        if: always()\n", job)
        self.assertNotIn("steps.native-pytest", job)
        self.assertNotIn("continue-on-error", job)
        self.assertNotIn("background:", job)

    def test_matrix_reports_match_collector_exactly(self):
        job = fleet.workflow_job(ROOT, "test", "ci.yml")
        collector = fleet.workflow_job(ROOT, "failure-identity", "ci.yml")
        matrix_line = next(line for line in job.splitlines() if "include: ${{" in line)
        report_line = next(line for line in collector.splitlines() if "expected-reports:" in line)
        # The three alternatives are ordered PR, daily full, routine push.
        selector = "github.event_name == 'pull_request' &&"
        daily = "(github.event_name == 'schedule' && github.event.schedule == '47 21 * * *') &&"
        for line in (matrix_line, report_line):
            self.assertIn(selector, line)
            self.assertIn(daily, line)
            self.assertLess(line.index(selector), line.index(daily))
        pr, full, push = map(json.loads, re.findall(r"'(\[.*?\])'", matrix_line))
        pr_reports, full_reports, push_reports = map(json.loads, re.findall(r"'(\[.*?\])'", report_line))
        self.assertCountEqual([(row["os"], row["python-version"]) for row in pr],
                              [("ubuntu-latest", "3.12"), ("ubuntu-latest", "3.12"), ("ubuntu-latest", "3.15")])
        self.assertCountEqual([(row["os"], row["python-version"]) for row in full],
                              [("ubuntu-latest", "3.12"), ("ubuntu-latest", "3.12"),
                               ("ubuntu-latest", "3.15"), ("windows-latest", "3.15"),
                               ("macos-latest", "3.15")])
        self.assertEqual(push, [row for row in full if row["os"] != "macos-latest"])
        # The 3.12 floor and its exam lane together run the whole suite once: same glob, opposite sides.
        for rows in (pr, full, push):
            floor = [row for row in rows if row["python-version"] == "3.12"]
            exam = [row for row in floor if row.get("exam") == "true"]
            self.assertEqual(len(exam), 1)
            self.assertEqual(exam[0]["tests"], "tests/test_exam_*.py")
            self.assertEqual([row["tests"] for row in floor if row not in exam], ["tests --ignore-glob=*/test_exam_*"])
            self.assertTrue(all("exam" not in row and "tests" not in row for row in rows if row["python-version"] != "3.12"))
        runtime = fleet.workflow_job(ROOT, "runtime", "ci.yml")
        extra_line = next(line for line in runtime.splitlines() if "extra-runners:" in line)
        self.assertIn("github.event_name == 'schedule' && github.event.schedule == '47 21 * * *' &&", extra_line)
        scheduled_extra, push_extra = map(json.loads, re.findall(r"'(\[.*?\])'", extra_line))
        self.assertEqual(scheduled_extra, [
            {"os": "windows-latest", "python": "3.12"}, {"os": "macos-latest", "python": "3.12"},
        ])
        self.assertEqual(push_extra, scheduled_extra[:1])
        for rows, reports in ((pr, pr_reports), (full, full_reports), (push, push_reports)):
            self.assertEqual(len({row["artifact"] for row in rows}), len(rows))
            self.assertCountEqual([f'junit-{row["artifact"]}/{row["report"]}' for row in rows], reports)
        self.assertIn('artifact-pattern: "junit-*"', collector)


if __name__ == "__main__":
    unittest.main()


# 🧰 Scripts: 📝 each one describes itself and ⌨️ one that reads sys.argv declares its arguments (argparse /
# cli_args). Read with ast, never run; the portfolio's script catalog reads the same facts.

class ScriptsDescribeThemselves(unittest.TestCase):
    def test_every_script_has_a_description_and_declared_arguments(self):
        fleet.check_scripts(fleet.repo_root(__file__))

    def test_pull_request_ci_stays_quick(self):
        # ⏱ push limited to branches, superseded PR runs cancelled, every job timed (fleet_check.check_ci)
        fleet.check_ci(fleet.repo_root(__file__))

    def test_root_scripts_import_only_the_standard_library(self):
        root = fleet.repo_root(__file__)
        for path in sorted(root.glob("*.py")):
            if path.name != "conftest.py":
                fleet.check_imports(root, path.name)

    def test_no_top_level_vendor_package_imports(self):
        assert fleet.check_no_vendor_package_imports(ROOT) == []


class SharedFailureHandoffTests(unittest.TestCase):
    def test_parity_has_only_the_automatic_ci_entry(self):
        parity = fleet.workflow_job(ROOT, "python-result-parity", "ci.yml")
        self.assertIn("github.event_name == 'pull_request' || github.event_name == 'push'", parity)
        self.assertIn('candidate-versions: "3.12"', parity)
        self.assertIn("compare-python-results@main", parity)

    def test_all_ci_prerequisites_reach_parent_collector(self):
        job = fleet.workflow_job(ROOT, "failure-identity", "ci.yml")
        self.assertIn("needs: [actionlint, vendor-lock, test, python-result-parity, runtime, follow-main]", job)
        # 🧵 The matrix reads no vendor-lock output, so it starts beside the lock check instead of
        # behind it; the lock check itself and its place among the collector's producers stay.
        test = fleet.workflow_job(ROOT, "test", "ci.yml")
        lock = fleet.workflow_job(ROOT, "vendor-lock", "ci.yml")
        self.assertIn("needs: [follow-main]", test)
        self.assertNotIn("needs.vendor-lock", test)
        for producer in (test, lock):
            self.assertIn("needs.follow-main.result == 'success'", producer)
            self.assertIn("needs.follow-main.outputs.result-commit-sha", producer)
            self.assertIn("steps.checkout.outputs.commit != needs.follow-main.outputs.result-commit-sha", producer)
            self.assertIn("needs.follow-main.outputs.result-tree-sha", producer)
            self.assertIn("git diff --exit-code", producer)
        self.assertIn('--xprobe-commit-sha="${{ steps.checkout.outputs.commit }}"', test)
        self.assertIn("needs.follow-main.outputs.result-commit-sha", job)
        runtime = fleet.workflow_job(ROOT, "runtime", "ci.yml")
        self.assertIn("checkout-ref: ${{ github.event_name == 'schedule' && needs.follow-main.outputs.result-commit-sha", runtime)
        self.assertIn("checkout-tree: ${{ github.event_name == 'schedule' && needs.follow-main.outputs.result-tree-sha", runtime)
        self.assertIn("require-synchronized-checkout:", fleet.workflow_job(ROOT, "actionlint", "ci.yml"))
        self.assertIn("needs: [follow-main]", lock)
        self.assertIn("python -S .vendor-sync-tools/tools/vendor_sync.py check --manifest vendor.lock.json", lock)
        self.assertEqual([line for line in test.splitlines() if line.startswith("    if: ")],
                         [line for line in lock.splitlines() if line.startswith("    if: ")])
        self.assertIn("if: ${{ !cancelled() && (github.event.schedule != '47 0-20,22-23 * * *' || contains(needs.*.result, 'failure')) }}", job)
        self.assertIn("producer-failed: ${{ contains(needs.*.result, 'failure') }}", job)
        self.assertIn("reusable-junit-identity.yml@main", job)
        self.assertIn("contents: read", job)
        self.assertIn("actions: read", job)
        self.assertNotIn(": write", job)


    def test_ci_tracked_bytecode_uses_canonical_binary_runner(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        helper = load_vendored("ssis_ci_checks", "scripts/ci_checks.py")
        provider = load_vendored("ssis_cli_args", "vendor/cli_args.py")
        self.assertIs(helper._cli, provider)
        self.assertFalse(hasattr(helper, "_run"))
        for output, expected in ((b"", 0), (b"bad.pyc\x00", 1)):
            with patch.object(provider, "run_command_bytes",
                              return_value=SimpleNamespace(stdout=output)) as run:
                self.assertEqual(helper.cmd_tracked_bytecode(), expected)
            self.assertEqual(run.call_args.args[0].argv[:4], ("git", "ls-files", "-z", "--"))
