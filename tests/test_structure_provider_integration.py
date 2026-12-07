"""Exercise actual merged sibling providers in the existing native CI lane."""
import os
from pathlib import Path
import sys
import unittest

from ssislib import load_vendored

_cli = load_vendored("ssis_cli_args", "vendor/cli_args.py")

ROOT=Path(__file__).resolve().parents[1]
PROVIDERS = ("PythDRagoras", "DRAgoWing", "ascii_artist", "PySaiyanWeBoo", "TalkCompress", "CaChereCyCle")  # staged at main


class StructureProviderIntegrationTests(unittest.TestCase):
    def test_structure_provider_suite(self):
        value=os.environ.get('SSIS_STRUCTURE_PROVIDER_ROOT')
        if not value:
            self.skipTest('structure providers (main) not staged')
        root=Path(value).resolve()
        for name in PROVIDERS:
            result = _cli.run_command(
                _cli.Command(["git", "-C", str(root/name), "rev-parse", "HEAD"]),
                cwd=ROOT, check=True, timeout=10, max_output_bytes=4096,
            )
            self.assertRegex(result.stdout.strip(), r'^[0-9a-f]{40}$', name)
        # The browser evidence needs only DRAgoWing, not the host HTML renderer.
        # Exercise the staged source with isolated imports and no site packages.
        probe = (
            'import importlib.util, pathlib, sys; '
            'sys.path.insert(0, sys.argv[1]); '
            'from dragowing import PLOTLY_JS_URL, verify_plotly_js; '
            'assert PLOTLY_JS_URL.startswith("https://"); '
            'assert verify_plotly_js(b"fixture") == b"fixture"; '
            'assert importlib.util.find_spec("pysaiyanweboo") is None'
        )
        observed = _cli.run_command(
            _cli.Command([sys.executable, "-I", "-S", "-c", probe, str(root/"DRAgoWing")]),
            cwd=ROOT, timeout=30, max_output_bytes=4096,
        )
        self.assertEqual(observed.returncode, 0, observed.stdout+'\n'+observed.stderr)
        env = _cli.build_env({"PYTHONPATH": os.pathsep.join(
            [str(ROOT)] + [str(root/name) for name in PROVIDERS])}, inherit=True)
        # Use a fresh stdlib-only interpreter and check actual imports, avoiding
        # installed packages, mock renderers or incidental sibling checkouts.
        script=(
            'import importlib, pathlib, sys, unittest; '
            'root=pathlib.Path(sys.argv[1]); '
            'providers=[("pythlib.coordinate_frames","PythDRagoras"),("dragowing","DRAgoWing"),("ascii_artist","ascii_artist"),("pysaiyanweboo","PySaiyanWeBoo"),("talkcompress","TalkCompress"),("cacherecycle","CaChereCyCle")]; '
            'assert all(pathlib.Path(importlib.import_module(m).__file__).resolve()'
            '.is_relative_to(root/r) for m,r in providers); '
            'suite=unittest.defaultTestLoader.discover("examples",pattern="test_structure_report.py"); '
            'assert suite.countTestCases() >= 13; '
            'sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())'
        )
        run = _cli.run_command(
            _cli.Command([sys.executable, "-S", "-c", script, str(root)]),
            cwd=ROOT, env=env, timeout=120, max_output_bytes=4 * 1024 * 1024,
        )
        self.assertEqual(run.returncode,0,run.stdout+'\n'+run.stderr)
